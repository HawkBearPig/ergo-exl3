# Quantizing Amazon Ergo (1.1T) to EXL3 on a single rented B300

When Amazon released [Ergo](https://huggingface.co/Amazon-FMR/Ergo-bf16) on December 1, 2026, the appeal was immediate: 1.1 trillion parameters, a million-token context window, and an open-weights license permitting local deployment, modification, and redistribution. Coming from a major US lab (alongside an honorable mention to Inkling), it also cleared a provenance bar that matters to organizations working under strict privacy, legal, or compliance rules. Teams in those domains can't send prompts to a third-party API, which means a model is only usable if they can run it on their own hardware.

The catch was size. Ergo's BF16 checkpoint weighs 2.2 TB, and even Amazon's smallest official release, a 4-bit MXFP4 build, takes 626 GB. That puts it past the memory ceiling of almost every local workstation or small-team cluster.

My local setup is four NVIDIA DGX Sparks with 128 GB of unified memory apiece (512 GB across the cluster, about 123 GiB usable per node), running [dgpp](https://github.com/HawkBearPig/dgpp). Three days after Ergo dropped, [HawkBearPig/Ergo-EXL3-3.08bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw) (435 GB) was answering requests on those four Sparks at 32 to 50 tok/s with a 491K-token context pool.

Getting from a 2.2 TB checkpoint to a fast 435 GB pack took a custom quantization driver gluing `transformers` to `exllamav3`, per-layer sensitivity profiling across all 64 layers, and one rented NVIDIA B300 pod on Runpod. Documented in this repository are the scripts, the 3.08 bpw recipe, and the steps to reproduce the entire build bit-for-bit on a fresh pod in 14 hours 33 minutes (about $143 at list price).

| | |
|---|---|
| Source model | [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16) (1.1T parameters, 2.2 TB) |
| Quantized output | [HawkBearPig/Ergo-EXL3-3.08bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw) (435 GB across 65 `safetensors` weight files) |
| Build hardware | 1 × NVIDIA B300 (268 GiB VRAM), 503 GB host RAM, 4 TB pod disk, [deployed on Runpod](https://console.runpod.io/deploy?gpu=B300&utm_source=stephen-hawkins&utm_medium=creator&utm_campaign=b300-supply-dec2026&utm_content=ergo-quantization) |
| Calibration set | 720 rows of 2,048 tokens (general text/code, chat-templated instruction data, tool-call traces) |
| Quantization pace | 13.1 minutes per MoE layer across 64 layers |
| End-to-end build time | 14 h 33 min on a fresh pod (8 min 58 s setup + 14 h 24 min build and parallel eval) |
| Build cost | ~$143 at Runpod's December 7, 2026 on-demand rates ($9.29/hr B300 + $0.55/hr 4 TB disk) |
| Faithfulness to BF16 | 0.0237 KL divergence vs. BF16 on held-out text (compared to 0.0250 for Amazon's 626 GB MXFP4 release) |
| Reproducibility | Clean rebuild on a second B300 pod matched all 65 published weight files tensor-for-tensor |
| Target runtime | Four DGX Sparks running [dgpp](https://github.com/HawkBearPig/dgpp) (32 to 50 tok/s single-stream, 491K-token shared KV pool) |

## Fitting 1.1 trillion parameters into 512 GB

Ergo is a sparse mixture-of-experts (MoE) model: layer 0 uses a standard dense feed-forward block, while layers 1 through 63 each hold 256 routed experts and activate 8 per token. Because a decode step reads roughly 5% of the parameter count, four Sparks have plenty of compute and memory bandwidth to serve the model once it is loaded. The constraint is capacity: all 1.1 trillion parameters still have to fit inside 512 GB of unified memory with enough headroom left for KV cache.

That memory budget works out to right around 3 bits per weight. Amazon's 626 GB release uses MXFP4, storing 4-bit floats with one shared scale per 32 weights for an effective width of 4.25 bpw. Shrinking the checkpoint another 30% meant dropping down near 3 bpw, where uniform block grids degrade rapidly.

EXL3, the quantization format introduced in [exllamav3](https://github.com/turboderp-org/exllamav3), handles sub-4-bit compression well because it quantizes whole matrices against real activation statistics instead of rounding weights one by one. It runs calibration text through the model to record an activation Hessian for each linear projection, applies blockwise Hadamard transforms with LDLQ error feedback so rounding error gets steered into directions observed inputs rarely excite, and packs the quantized tiles with a trellis code. EXL3 also accepts any integer bit width per matrix. Since 98% of Ergo's parameters live in routed experts whose sensitivity varies sharply by depth, a recipe can spend bits where a layer needs them and shave bits where early layers absorb noise cleanly.

On the serving side, `dgpp` already had GPU decode kernels for EXL3. On the build side, `exllamav3` didn't have an Ergo model implementation, so its built-in converter couldn't load the checkpoint. Writing a standalone driver (`ergoq.py`) that executes the official Ergo layer from `transformers` and passes each linear matrix and its collected Hessian into `exllamav3`'s quantizer library was much simpler than porting the full architecture.

## Running the build on a single B300

Even when the goal is local serving, you can't quantize a 2.2 TB BF16 checkpoint on 512 GB of desktop hardware. Quantization is a one-shot batch job that wants fast multi-terabyte disk, generous host RAM, and enough single-GPU memory to hold an entire layer alongside calibration activations.

`exllamav3` quantizes one transformer layer at a time and expects the active layer to reside on a single GPU. For Ergo, one BF16 MoE layer takes 32.5 GiB. On top of the layer weights, `ergoq.py` keeps the running hidden states of the quantized model in VRAM across all 720 calibration sequences (another 45 GiB), while holding the matching 45 GiB stream of BF16 reference hidden states in system RAM. Before layer 0 even loads, you also need 2.2 TB of disk to stage the BF16 source shards.

Renting one NVIDIA B300 (268 GiB VRAM) on Runpod kept the entire quantization loop on a single device, avoiding any tensor-parallel or multi-GPU plumbing inside the driver. Runpod had single B300 pods available by the hour with 503 GB of host RAM and 4 TB of container disk, and both pods I rented pulled all 2.2 TB of BF16 weights from Hugging Face in under nine minutes (~4.1 GB/s sustained). During the run, `ergoq.py` peaked at 132 GiB of VRAM and 126 GiB of host RAM; running the held-out evaluation concurrently in a second session used up to 58 GiB more on each side while keeping the B300's encoder busy throughout. A smaller GPU tier might also fit the build alone, though I haven't tested one.

## Designing the 3.08 bpw recipe

### Dual-stream layer-by-layer calibration

`ergoq.py` steps through the 64 layers sequentially while maintaining two parallel activation streams over the calibration set: a pure BF16 reference stream and the quantized pack's actual output stream so far. Each new layer collects its Hessians from the quantized stream, allowing later layers to compensate for error introduced upstream. Within each MoE layer, every routed expert calibrates on the subset of tokens the router dispatches to it, weighted by their routing probabilities.

### Layer sensitivity, from 3.25 bpw to 3.08 bpw

During my initial 45-hour exploratory rental on a B300, I profiled expert quantization error across all 64 layers (`survey.py`, `sens2.py`, `alloc.py`) before committing to a full build. Two structural asymmetries stood out right away. In layer 1, 2-bit `up_proj` and 3-bit `down_proj` produce tiny relative output errors (0.010 and 0.022, vs. 0.052 for Amazon's MXFP4 experts), whereas deeper in the network `up_proj` becomes roughly 14× harder to quantize cleanly while `down_proj` stays comparatively flat; setting separate widths for `up_proj` and `down_proj` pays off immediately. Depth also changes how much a given amount of expert noise hurts final predictions: relative to an average layer, a unit of expert error carries an output sensitivity weight of 0.36 in layers 1 to 15, 0.70 in layers 16 to 31, 1.60 in layers 32 to 47, and 1.30 in layers 48 to 63.

My first complete build landed at [3.25 bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw) under a conservative rule: no layer's routed experts could exceed the noise of Amazon's MXFP4 experts at that layer, with attention and shared-expert projections kept at 6 bits. It ran cleanly on the four Sparks, taking 107.7 GiB of weights out of 123 GiB per node and scoring a 0.0208 KL divergence from BF16. What remained for KV cache was tight, though: across four concurrent request slots, the cluster only had room for a shared 159K-token context pool. On a model built for million-token agentic sessions, 159K fills up fast.

To open up context headroom, I built `recipe308.json` at 3.08 bpw by relaxing the per-layer expert noise ceiling to 1.6× MXFP4 and dropping the attention and shared-expert matrices from 6 bits to 5 bits starting at layer 7 (the output head stays at 6 bits, and layer 0's dense FFN uses 6 bits). Across the 63 MoE layers, the solver assigns 2, 3, or 4 bits per projection:

```
layer      123456789012345678901234567890123456789012345678901234567890123
up_proj    222222223333223333333333333333333344343433333333333333334333333
down_proj  333333333333333333433443333333433444443433333333333333333333333
```

Although attention and the shared expert hold just 2% of total parameters, every decoded token reads all of them, so narrowing them from 6 to 5 bits trims per-token weight traffic by about 7%. Dropping from 3.25 bpw to 3.08 bpw also frees 5.5 GiB on every Spark. When each node is nearly full, freeing 5.5 GiB/node triples the usable shared context pool from 159K tokens to 491K tokens.

### Calibration mix and MoE token starvation

Because EXL3 shapes rounding error around observed activations, calibration data matters more in a 256-expert MoE than in a dense model. With top-8 routing, token traffic splits unevenly: in a 500-row pilot test (`deep.py`), the median expert at layer 20 saw 17,000 tokens while the least-routed expert saw only 1,200. Cutting the calibration set in half raised expert output error by 2% to 7%.

Prompt structure mattered just as much. Every real request hits Ergo wrapped in its chat template, and raw pretraining text never exposes the quantizer to turn delimiters, reasoning blocks, or tool-call syntax. Testing across sampled experts at three depths showed that adding chat-formatted sequences reduced expert error on chat and tool-call inputs by 3% to 15%. Conversations built from real instruction datasets outperformed synthetic chats by ~10% on normal dialogue, whereas synthetic multi-turn tool traces won on tool calls, so both stayed in the final mix (`720` rows of `2,048` tokens, `45 GiB` per activation stream):

| Rows | Composition | Role |
|---:|---|---|
| 360 | `exllamav3`'s standard blend of general text, code, and technical prose | Broad baseline activation coverage |
| 280 | Multi-turn chat built from GSM8K, CodeAlpaca, and Dolly in Ergo's chat template (using GSM8K worked solutions inside the reasoning block) | Realistic instruction, code, and reasoning turns |
| 80 | Synthetic tool-call sessions (system, user, reasoning, tool-call, and tool-result turns populated with code and technical text) | Tool-use control tokens and structured payloads |

Every tenth entry of each instruction dataset is excluded from calibration and reserved for evaluation. Literary fiction and formal specification prose make up very little of those 720 rows, which shows up directly in the evaluation breakdown below: those are the two slices where 3.08 bpw slightly trails MXFP4.

## Measuring faithfulness against BF16 and MXFP4

To measure quantization loss directly against the source checkpoint, `evalpack.py` runs both BF16 and a quantized model layer by layer over 197,781 held-out tokens and records four metrics:

| Metric | Definition |
|---|---|
| Hidden-state error | Median per-token relative L2 error of the residual stream against BF16 after a given layer |
| KL divergence | Next-token distribution divergence from BF16, in nats per token |
| Top-1 agreement | Share of tokens where the quantized model's top prediction matches BF16 |
| Perplexity | Standard token perplexity of each model on the slice |

The held-out suite spans five slices, scoring only assistant-generated tokens (reasoning, replies, and tool calls) on the conversational rows:

| Slice | Source | Evaluated tokens |
|---|---|---:|
| Chat sessions | 96 sessions built from held-out GSM8K, CodeAlpaca, and Dolly items | 103,416 |
| Tool-call sessions | 24 synthetic tool-use sessions built from the files below | 24,767 |
| Source code | One file each from CPython, Linux, Rust, and TypeScript | 32,752 |
| Technical writing | HTTP Semantics specification (RFC 9110) | 12,282 |
| Literary prose | *Pride and Prejudice* and *Moby-Dick* | 24,564 |

Before trusting those figures, I checked (`refcheck.py`, `checks.py`) that `ergoq.py`'s BF16 forward pass matches `transformers` bit-for-bit on dense layer 0 and agrees on at least 99.7% of tensor elements across MoE layers. I also ran Amazon's 626 GB MXFP4 checkpoint through the exact same pipeline as a reference point. Deep MoEs amplify tiny numerical perturbations from layer to layer: in `dense_test.py`, quantizing *only* the attention, shared-expert, and head projections to 6 bits while leaving every single routed expert in pure BF16 still shifts the final hidden state by 7.1%. Comparing against MXFP4 tells you much more than comparing raw residual drift against zero.

| Slice | KL (3.08 bpw) | KL (MXFP4) | Top-1 agree (3.08) | Top-1 agree (MXFP4) | PPL (BF16) | PPL (3.08) | PPL (MXFP4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chat sessions | 0.0113 | 0.0140 | 97.62% | 97.27% | 2.253 | 2.256 | 2.252 |
| Tool-call sessions | 0.1111 | 0.1104 | 91.82% | 91.78% | 2.738 | 2.830 | 2.799 |
| Source code | 0.0131 | 0.0143 | 98.64% | 98.62% | 1.140 | 1.148 | 1.151 |
| Technical writing | 0.0155 | 0.0126 | 98.59% | 98.63% | 1.122 | 1.137 | 1.134 |
| Literary prose | 0.0061 | 0.0053 | 99.39% | 99.37% | 1.083 | 1.087 | 1.086 |
| All held-out tokens | 0.0237 | 0.0250 | 97.34% | 97.15% | 1.803 | 1.817 | 1.812 |

Residual-stream drift across depth tracks MXFP4 closely from start to finish:

| After layer | 7 | 15 | 23 | 31 | 39 | 47 | 55 | 63 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ergo-EXL3-3.08bpw | 2.6% | 5.0% | 6.4% | 7.5% | 8.6% | 6.3% | 13.0% | 17.1% |
| Amazon MXFP4 | 3.1% | 5.0% | 7.1% | 7.0% | 8.7% | 6.4% | 12.6% | 17.9% |

Overall, the 3.08 bpw pack takes about a 14% KL hit relative to its 3.25 bpw sibling (`0.0237` vs. `0.0208`), yet still edges out Amazon's 44%-larger MXFP4 checkpoint (`0.0250`), winning on chat and source code, tying on tool calls, and trailing slightly on RFC 9110 and 19th-century fiction.

Teacher-forced metrics like these have obvious limits: BF16 scores a perplexity of 1.08 to 1.14 on the public source files, RFC 9110, and classic novels because it largely memorized them during pretraining (so the chat and tool-call slices carry most of the real signal), and next-token KL on static text is different from multi-step task accuracy. Once deployed across the four DGX Sparks under `dgpp`, the 3.08 bpw pack decodes single requests at 32 to 50 tok/s, solves 157/164 HumanEval problems, and scores 292/300 on GSM8K; full throughput and task tables are in [dgpp's benchmarks](https://github.com/HawkBearPig/dgpp/blob/master/docs/benchmarks.md). Because 3.08 bpw is also the checkpoint other runtime developers have picked up, it's the recipe packaged here.

## Reproducing the build on Runpod

On December 7, 2026, I validated the cleaned-up two-script recipe from scratch on a fresh Runpod B300 pod. Every quantized tensor across all 65 output `safetensors` files came out bit-identical to the published Hugging Face checkpoint, and the automated evaluation reproduced every number in the tables above.

```bash
git clone https://github.com/HawkBearPig/ergo-exl3 /workspace/ergo-exl3
cd /workspace/ergo-exl3
bash setup.sh           # ~9 minutes: venv, compiled exllamav3, 2.2 TB BF16 + 626 GB MXFP4 weights, pinned text
bash run.sh             # 14 h 24 min: quantizes all 64 layers + head in tmux alongside the BF16/MXFP4 evaluation
```

If you only want to build and evaluate the EXL3 pack without downloading Amazon's 626 GB MXFP4 baseline, pass `no-mxfp4` (`bash setup.sh no-mxfp4`), which trims peak disk usage from 3.4 TB to roughly 2.8 TB.

### Pod configuration

Open Runpod's [B300 deployment page](https://console.runpod.io/deploy?gpu=B300&utm_source=stephen-hawkins&utm_medium=creator&utm_campaign=b300-supply-dec2026&utm_content=ergo-quantization) and match the tested settings below:

| Setting | Tested configuration |
|---|---|
| GPU | 1 × NVIDIA B300 SXM6 (268 GiB VRAM) |
| Host CPU / RAM | 43 vCPU, 503 GB system RAM |
| Template | Runpod PyTorch 2.8.0 (template ID `hywnp7k0yl`, image `runpod/pytorch:1.5.0-cu1281-torch280-ubuntu2404`) |
| Storage | 4,000 GB (4 TB) Container Disk, 0 GB Volume Disk |
| Access | SSH over exposed public TCP port |
| Region tested | `US-WA-2` |

The PyTorch 2.8.0 image ships with Ubuntu 24.04, CUDA 12.8, `uv`, `git`, and `tmux` preinstalled. Pay attention to host RAM headroom and how Runpod treats container disks before starting a 14-hour run. `ergoq.py` holds the 45 GiB BF16 activation stream in host RAM and stages a second 45 GiB copy in RAM whenever it writes a resume checkpoint, peaking at 126 GiB RSS, while `evalpack.py` running alongside it peaks at 58 GiB RSS. Both pods I rented came with 503 GB of host RAM. As of December 7, 2026, Runpod lists some B300 hosts starting at 188 GB of RAM; `126 + 58 GiB` would nearly saturate 188 GB, and I haven't tested a smaller-RAM host (if you land on one, run `evalpack.py` after the build finishes instead of concurrently).

On disk, the completed workspace holds 2.2 TB of BF16 weights, 0.63 TB of MXFP4 weights, 0.44 TB for the finished EXL3 pack, and 0.1 TB (97 GB) of working resume state, totaling 3.4 TB used. Keep in mind that Runpod wipes Container Disk whenever a pod stops, whereas Volume Disk (mounted at `/workspace`) persists across stops until termination. I put all 4 TB on Container Disk because the weights download in under nine minutes and I terminated the pod right after verification; allocate the 4 TB as Volume Disk if you need stop/start persistence. Either way, fund your Runpod balance for the full run up front: when an account without a network volume hits $0.00, Runpod terminates the pod automatically and wipes its container disk.

### Step 1: `setup.sh` (8 min 58 s)

`setup.sh` overlaps the Hugging Face weight downloads with compiling `exllamav3`'s CUDA extension. It is safe to re-run; on an already prepared pod it checks every artifact and exits in 4 seconds.

| Setup stage | Elapsed wall time |
|---|---:|
| Create `/workspace/venv` (`--system-site-packages`) and install `transformers==5.25.0` | 1 s |
| Fetch calibration and evaluation datasets/files and verify SHA-256 against `text_sha256.txt` | 10 s |
| Download `Amazon-FMR/Ergo` (MXFP4 baseline, 626 GB) | 4 min 38 s |
| Clone and compile `exllamav3` (`b1adc573`) with CUDA kernels | 8 min 43 s |
| Download `Amazon-FMR/Ergo-bf16` (65 shards, 2.2 TB) | 8 min 53 s |
| Run environment and shard count assertions | 8 min 58 s |

Automating `setup.sh` for a cold B300 container turned up a few environment quirks worth knowing if you modify the script. Installing `exllamav3` with a plain `uv pip install` pulls a PyPI `torch` wheel into `/workspace/venv` that shadows Runpod's preinstalled CUDA 12.8 build, so `setup.sh` parses `pyproject.toml` to install non-Torch/Triton dependencies first, compiles `exllamav3` with `--no-build-isolation --no-deps`, and asserts afterward that `torch.__file__` still resolves outside `/workspace/venv`. Because CUDA 12.8's `nvcc` doesn't recognize the B300 architecture target by name yet, the extension compiles cleanly with `TORCH_CUDA_ARCH_LIST=10.0`. Every text source is also pinned to a release tag or commit hash; `gutenberg.org` refuses connections from several datacenter IP blocks, so *Pride and Prejudice* and *Moby-Dick* pull from GitHub's GITenberg mirrors.

### Step 2: `run.sh` (14 h 24 min)

`run.sh` starts two detached `tmux` sessions (`build` and `eval`) that activate `/workspace/venv` and record start/exit timestamps in `/workspace/logs/`.

In the `build` session, `ergoq.py` quantizes layers 0 through 63, saving a 97 GB resume checkpoint every 8 layers, and `finish.py` quantizes the output head while writing `config.json`, tokenizer assets, and `SHA256SUMS`:

```bash
EXL3_QT_OPTIMIZED=1 python ergoq.py --rows 720 --chat-rows 80 --natural-rows 280 \
    --recipe recipe308.json --out /workspace/out/Ergo-EXL3-3.08bpw \
    --work /workspace/work_Ergo-EXL3-3.08bpw --state-every 8 --expert-batch 16
python finish.py /workspace/out/Ergo-EXL3-3.08bpw /workspace/work_Ergo-EXL3-3.08bpw recipe308.json
```

Setting `EXL3_QT_OPTIMIZED=1` enables `exllamav3`'s tuned encoder kernels, which `exllamav3` doesn't select automatically on B300 hardware. On an idle B300, `qt_bench.py` clocks those kernels at 1.15× to 1.45× the speed of the default path across our expert bit widths with identical output hashes.

In the `eval` session, `evalpack.py` scores MXFP4 against BF16 first (31 minutes), then follows the new EXL3 layer files as `ergoq.py` writes them, finishing about two minutes after the output head lands and writing the formatted comparison tables to `/workspace/logs/tables.md`:

```bash
python evalpack.py mxfp4
python evalpack.py /workspace/out/Ergo-EXL3-3.08bpw
python evaltable.py mxfp4 Ergo-EXL3-3.08bpw
```

Each `evalpack.py` invocation is self-contained and only needs BF16 plus the checkpoint being scored. If a run stops partway through, running `bash run.sh` again resumes both `build` and `eval` from their latest saved checkpoints.

### Verifying bit-exact reproduction and uploading

Raw file SHA-256 hashes differ across two `safetensors` builds even when every tensor is identical, because `safetensors` writes header metadata entries in an order that varies from run to run. `packsum.py` sorts the JSON header keys before hashing the header and raw tensor byte buffers. Reading all 435 GB takes about 11 minutes, and an empty `diff` confirms a tensor-for-tensor match against the published pack:

```bash
/workspace/venv/bin/python packsum.py /workspace/out/Ergo-EXL3-3.08bpw | diff - CONTENT_SHA256SUMS
```

On the December 7 validation pod, all 65 `safetensors` shards matched with zero diff, all 64 per-layer error reports matched to the final digit, and `tables.md` reproduced every published accuracy figure for both 3.08 bpw and MXFP4.

If you want to push a build to Hugging Face, `hfup.py` can run in a separate `tmux` window while the build is underway (uploading completed layer shards while the GPU is already busy instead of burning rental hours afterward) or once the build finishes. It reads a token from `/root/.secrets/hf_token` or your cached Hugging Face CLI login, creates the target repository as private if it doesn't exist, and uploads the shards along with a `tools/` copy of the build scripts:

```bash
/workspace/venv/bin/python hfup.py <hf-user>/Ergo-EXL3-3.08bpw /workspace/out/Ergo-EXL3-3.08bpw
```

### Runtime and cost breakdown

Wall-clock timings from the clean December 7 validation pod:

| Stage | Duration |
|---|---:|
| `setup.sh` (environment, compile, 2.83 TB of weights, text) | 8 min 58 s |
| Tokenizing and preparing 720 calibration rows | 1 min |
| Quantizing 64 transformer layers (13.1 min/layer mean on MoE layers) | 13 h 50 min |
| Writing 8 periodic 97 GB resume checkpoints | 17 min |
| Quantizing 6-bit output head, config, and file SHA-256 pass (`finish.py`) | 14 min |
| Total `build` session (including ~2 min between steps) | 14 h 24 min |
| End-to-end (`setup.sh` + `run.sh`) | 14 h 33 min |

Within each 13.1-minute MoE layer, the EXL3 quantizer accounts for 88% of wall time, with the remaining 12% split between forward passes and writing the shard to disk. Running the 31-minute MXFP4 baseline evaluation concurrently in the background added roughly 2.5 minutes to each of the three layer builds it overlapped; the pack's own evaluation trailed the build and finished while `finish.py` was computing final checksums.

At Runpod's December 7, 2026 on-demand pricing ($9.29/hr for the B300 plus $0.55/hr for 4 TB of pod disk), the 14h 33m setup and build comes to about $143. For comparison, my initial exploratory B300 pod (billed at $10.49/hr the week before) ran for about 45 hours (~$477 total), covering the 64-layer sensitivity survey, calibration ablations, the 3.25 bpw and 3.23 bpw packs, this 3.08 bpw pack, and one run I stopped partway through.

## Repository layout

| File | Purpose |
|---|---|
| `setup.sh` | Prepares a fresh B300 pod: Python venv, compiled `exllamav3`, BF16/MXFP4 weights, and pinned text |
| `run.sh` | Starts or resumes the `build` and `eval` pipelines inside `tmux` |
| `ergoq.py` | Layer-by-layer quantization driver feeding `transformers`' Ergo forward pass into `exllamav3` |
| `recipe308.json` | Per-layer `up_proj`, `down_proj`, dense/shared-expert, and output-head bit widths for 3.08 bpw |
| `finish.py` | Quantizes the output head and writes `config.json`, tokenizer files, and `SHA256SUMS` |
| `evalpack.py` | Evaluates an EXL3 pack or Amazon's MXFP4 checkpoint against BF16 on held-out slices |
| `evaltable.py` | Formats side-by-side Markdown comparison tables from `evalpack.py` outputs |
| `packsum.py` | Computes metadata-order-independent content SHA-256 sums for `safetensors` shards |
| `CONTENT_SHA256SUMS`, `text_sha256.txt` | Reference content hashes for the published 65 weight shards and the 10 calibration/eval source files |
| `hfup.py` | Watches an output directory and uploads completed shards and `tools/` scripts to Hugging Face |
| `refcheck.py`, `checks.py` | Check `ergoq.py`'s forward pass on real text and layer-by-layer against `transformers` |
| `deep.py` | Calibration dataset comparisons (size, chat template formatting, real vs. synthetic sessions) |
| `survey.py`, `sens2.py`, `shape.py`, `shape_fit.py`, `weights.py`, `alloc.py` | Per-layer quantization error survey, depth-sensitivity weighting, and bit-allocation solver |
| `dense_test.py` | Measures drift from quantizing only attention, shared-expert, and head projections at 4, 5, and 6 bits |
| `qt_bench.py` | Times default vs. `EXL3_QT_OPTIMIZED=1` encoder kernels on B300 and verifies identical output |

`sidelock.py` is an internal helper imported by the recipe scripts, and `sens.py` and `cmp_l1.py` are helper modules used by the measurement scripts.

The files above `refcheck.py` make up the production recipe (`setup.sh`, `run.sh`, `ergoq.py`, `finish.py`, `evalpack.py`, `evaltable.py`, and `packsum.py` all ran unmodified on the December 7 validation pod, and `hfup.py` passed a trial upload to a private Hub repo). Compared with the scripts archived under [`tools/`](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw/tree/main/tools) in the first build, `ergoq.py` and `finish.py` gained per-layer `dense_bits` lists in the recipe JSON so the whole pack builds in a single run, while `evalpack.py` and `hfup.py` are single-pack forms of the original batch scripts. All survey and ablation scripts are byte-for-byte the files that ran during the initial research build.

## Disclosure

The initial research and quantization builds were independent and self-funded. After I shared the resulting packs on Reddit, the team at Runpod reached out about putting together a reproducible build recipe and technical write-up, and provided compute credits for the clean validation run as well as follow-up quantization work. I also participate in Runpod's partner program, which earns a commission on referred customers' usage, and the B300 deployment links in this README include Runpod campaign tracking.

## License

The quantized weights derive from Amazon Ergo and are distributed under the Amazon Ergo Open-Weights License and its Acceptable Use Policy. Quantization uses [exllamav3](https://github.com/turboderp-org/exllamav3) by turboderp (MIT License). The scripts in this repository are released under the [Apache License 2.0](LICENSE).
