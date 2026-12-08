#!/bin/bash
# Starts the build and the evaluation, each in its own tmux session, and returns.
#
#   bash run.sh [pack name] [recipe]       defaults: Ergo-EXL3-3.08bpw and recipe308.json beside this script
#
#   build    quantizes the 64 layers, then the head, and writes the config and checksums
#   eval     scores Amazon's MXFP4 release against BF16 on the held-out rows, then the pack on the same rows,
#            following its layer files as they appear, and writes both tables to logs/tables.md
#
# After a stop, run it again: the build resumes from its last saved state and the evaluation from its own.
set -euo pipefail
ROOT=/workspace
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:-Ergo-EXL3-3.08bpw}
RECIPE=${2:-$HERE/recipe308.json}
OUT=$ROOT/out/$NAME
WORK=$ROOT/work_$NAME
LOG=$ROOT/logs
mkdir -p $LOG
STAMP='date -u +%Y-%m-%dT%H:%M:%SZ'

job() {     # job <session> <command>: one tmux session, with its start and end in times.log
    if tmux has-session -t "=$1" 2>/dev/null; then
        echo "$1: already running"
        return
    fi
    tmux new -d -s "$1" "cd $HERE && . $ROOT/venv/bin/activate && echo \"\$($STAMP) $1 start\" >> $LOG/times.log && $2; echo \"\$($STAMP) $1 exit \$?\" >> $LOG/times.log"
    echo "$1: started"
}

job build "EXL3_QT_OPTIMIZED=1 python ergoq.py --rows 720 --chat-rows 80 --natural-rows 280 --recipe $RECIPE --out $OUT --work $WORK --state-every 8 --expert-batch 16 >> $LOG/build.log 2>&1 && python finish.py $OUT $WORK $RECIPE >> $LOG/finish.log 2>&1"
EVAL="python evalpack.py $OUT >> $LOG/eval_$NAME.log 2>&1"
if [ -d $ROOT/models/Ergo-mxfp4 ]; then      # one pass at a time: the MXFP4 pass first, then the pack
    EVAL="python evalpack.py mxfp4 >> $LOG/eval_mxfp4.log 2>&1 && $EVAL && python evaltable.py mxfp4 $NAME > $LOG/tables.md"
fi
job eval "$EVAL"
echo "logs in $LOG. Watch the build with: tail -f $LOG/build.log"
