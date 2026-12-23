#!/bin/bash
# Train every engine for 80 steps on one seed, one after the other, then score all adapters with one evaluator.
# run_l4.sh {q4|q8} SEED [WORKDIR]    results in WORKDIR/results, ready for plot_launch.py
set -euo pipefail
Q=$1; SEED=$2; HERE=$(cd "$(dirname "$0")" && pwd); W=${3:-/content/h2h}; R=$W/results; mkdir -p "$R"
case $Q in
  q4) M=$(find "$W/models" -name '*UD-IQ4_XS-00001-of-*.gguf' | head -1); RUSKIN="standard"; OFFLOAD="--offload-layers 6" ;;
  q8) M=$(find "$W/models" -name '*Q8_0-00001-of-*.gguf' | head -1); RUSKIN="standard fast"; OFFLOAD="" ;;  # Unsloth's own choice was fastest
  *) echo "q4 or q8"; exit 2 ;;
esac
COMMON="--plan $W/plan_8k.json --seed $SEED --steps 80 --no-eval --snap-every 10"
fresh() { python3 "$HERE/evict.py" "$1" "$W/models"; }  # cold page cache, then stamp the start time

ruskin() {
  D=$R/${Q}_$1_s$SEED; fresh "$D"
  "$W/ruskin/bin/python" "$HERE/run_ruskin.py" --model "$M" $COMMON --preset "$1" --out "$D" \
    --train-data "$W/data/train.jsonl" --eval-data "$W/data/eval_loss.jsonl" > "$D/job.log" 2>&1
}
unsloth() {
  D=$R/${Q}_unsloth_s$SEED; fresh "$D"
  UNSLOTH_FROZEN_TABLE_READER=pread PATH=$W/unsloth/bin:$PATH "$W/unsloth/bin/python" "$HERE/run_unsloth.py" --stock --gguf "$M" $COMMON \
    --batching unsloth_packed --rows-per-micro 8 --optim adamw_8bit --max-seq 2048 $OFFLOAD --out "$D" > "$D/job.log" 2>&1
}
ruskin standard; unsloth
if [ "$Q" = q8 ]; then ruskin fast; fi

NAMES=""; for e in $RUSKIN unsloth; do NAMES+=",${Q}_${e}_s$SEED"; done; NAMES=${NAMES#,}
python3 "$HERE/snap_times.py" $(for n in ${NAMES//,/ }; do echo "$R/$n"; done)
"$W/ruskin/bin/python" "$HERE/score.py" "$M" "$W/data/eval_2048.jsonl" "$R" "$R/score_${Q}_s$SEED.json" 80,10,40,20,60 "$NAMES"
