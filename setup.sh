#!/bin/bash
# Prepares a fresh Runpod B300 pod for the Ergo EXL3 build: the Python environment, exllamav3, the weights and
# the text files. Run it from anywhere. It is safe to run again: finished steps are skipped and the downloads
# resume.
#
#   bash setup.sh             everything
#   bash setup.sh no-mxfp4    without Amazon's MXFP4 release (626 GB), which only the baseline evaluation reads
#
# Needs an image with PyTorch 2.8 for CUDA 12.8, uv, git, tmux and the CUDA compiler under /usr/local/cuda.
set -euo pipefail
ROOT=/workspace
HERE=$(cd "$(dirname "$0")" && pwd)
EXL3_COMMIT=b1adc573
TRANSFORMERS=5.25.0
LOG=$ROOT/logs
mkdir -p $ROOT/models $ROOT/chat_data $ROOT/eval_text $LOG
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%S)] +$(( $(date +%s) - T0 ))s $*" | tee -a $LOG/setup.log; }

say "environment"
[ -d $ROOT/venv ] || uv venv -q --system-site-packages --python /usr/bin/python3 $ROOT/venv
. $ROOT/venv/bin/activate
uv pip install -q -U "huggingface_hub[hf_xet]"
uv pip install -q setuptools wheel "transformers==$TRANSFORMERS" sentencepiece protobuf safetensors

say "weights: downloads start"
( hf download Amazon-FMR/Ergo-bf16 --local-dir $ROOT/models/Ergo-bf16 --max-workers 16 > $LOG/dl_bf16.log 2>&1 \
    && say "weights: BF16 down" ) &
BF=$!
MX=
if [ "${1:-}" != no-mxfp4 ]; then
    ( hf download Amazon-FMR/Ergo --local-dir $ROOT/models/Ergo-mxfp4 --max-workers 16 > $LOG/dl_mxfp4.log 2>&1 \
        && say "weights: MXFP4 down" ) &
    MX=$!
fi

say "text files"
# every source is pinned to a release or a commit, and the checksums below must match the files the published
# figures used. gutenberg.org refuses some data-center addresses, so the two novels come from its GitHub mirror
get() { [ -s "$1" ] || curl -sSL --fail --retry 5 --retry-delay 3 -o "$1" "$2"; }
GH=https://raw.githubusercontent.com
cd $ROOT/chat_data
[ -s databricks-dolly-15k.jsonl ] || hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl --repo-type dataset \
    --revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a --local-dir . > /dev/null
[ -s code_alpaca_20k.json ] || hf download sahil2801/CodeAlpaca-20k code_alpaca_20k.json --repo-type dataset \
    --revision 152bb5e9a29651266b018106053980070a0521a1 --local-dir . > /dev/null
get gsm8k_train.jsonl $GH/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl
cd $ROOT/eval_text
get base_events.py $GH/python/cpython/v3.12.0/Lib/asyncio/base_events.py
get core.c $GH/torvalds/linux/v6.6/kernel/sched/core.c
get vec_mod.rs $GH/rust-lang/rust/1.75.0/library/alloc/src/vec/mod.rs
get scanner.ts $GH/microsoft/TypeScript/v5.3.3/src/compiler/scanner.ts
get rfc9110.txt https://www.rfc-editor.org/rfc/rfc9110.txt
get pg1342.txt $GH/GITenberg/Pride-and-Prejudice_1342/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342.txt
get pg2701.txt $GH/GITenberg/Moby-Dick--Or-The-Whale_2701/bdf1948e6cd00963730971e5624e764a35f238c3/2701.txt
( cd $ROOT && sha256sum --quiet -c $HERE/text_sha256.txt ) || { say "a text file differs from the one the published figures used"; exit 1; }

say "exllamav3 $EXL3_COMMIT"
[ -d $ROOT/exllamav3/.git ] || git clone -q https://github.com/turboderp-org/exllamav3 $ROOT/exllamav3
cd $ROOT/exllamav3
git checkout -q $EXL3_COMMIT
if [ ! -f .ready-$EXL3_COMMIT ]; then
    # its requirements other than torch, then the extension itself. Without --no-deps uv puts a torch of its
    # own in front of the image's
    python - <<'EOF'
import subprocess, tomllib
deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
deps = [d for d in deps if not d.startswith(("torch", "triton"))]
subprocess.run(["uv", "pip", "install", "-q", *deps], check=True)
EOF
    # the CUDA 12.8 compiler does not know the B300's architecture: compile for 10.0
    export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=10.0 MAX_JOBS=32
    uv pip install -q --no-build-isolation --no-deps -e . > $LOG/exllamav3_install.log 2>&1
    touch .ready-$EXL3_COMMIT
fi
say "exllamav3 ready"

say "weights: waiting for the downloads"
wait $BF || { say "the BF16 download failed, see $LOG/dl_bf16.log"; exit 1; }
[ -z "$MX" ] || wait $MX || { say "the MXFP4 download failed, see $LOG/dl_mxfp4.log"; exit 1; }

say "checks"
uv pip freeze > $LOG/env_freeze.txt
python - <<'EOF' 2>&1 | tee -a /workspace/logs/setup.log
import glob, os, torch, transformers
from transformers.models import ergo                        # the release that knows the model
from exllamav3.modules.quant.exl3_lib import quantize       # the compiled quantizer
assert not torch.__file__.startswith("/workspace/venv"), "the image's torch is shadowed: " + torch.__file__
assert torch.cuda.is_available()
size = lambda d: sum(os.path.getsize(f) for f in glob.glob(d + "/*")) / 1e9
bf = glob.glob("/workspace/models/Ergo-bf16/model-*.safetensors")
assert len(bf) == 65, f"{len(bf)} BF16 shards of 65"
print(f"torch {torch.__version__}, transformers {transformers.__version__}, {torch.cuda.get_device_name(0)} "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
print(f"BF16 {size('/workspace/models/Ergo-bf16'):.0f} GB in {len(bf)} shards, "
      f"MXFP4 {size('/workspace/models/Ergo-mxfp4'):.0f} GB, "
      f"text files {len(glob.glob('/workspace/chat_data/*')) + len(glob.glob('/workspace/eval_text/*.*'))}")
EOF
say "setup done"
