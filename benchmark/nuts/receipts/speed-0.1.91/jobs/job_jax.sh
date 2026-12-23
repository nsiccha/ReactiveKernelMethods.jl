#!/usr/bin/env bash
# The JAX arms against BlackJAX: harness panel, the decision's batched setting, cold starts
# and a warm-up round. Usage: job_jax.sh cpu|gpu <modules directory> [calls per round]
set -uo pipefail
KIND=$1
MODULES=$(readlink -f "$2")
CALLS=${3:-5}
OUT=speed-out/jax-$KIND
mkdir -p "$OUT"
PY=kb-jax-python; [ "$KIND" = gpu ] && PY=kb-jax-cuda-python
export PYTHONPATH="$MODULES:$PWD/python:$PWD/test:$PWD/benchmark/nuts"
B=benchmark/nuts
{
  echo "host=$(hostname) date=$(date -Is) kind=$KIND kb_cpus=${KB_COMPUTE_CPUS:-?} pjrt_nproc=${PJRT_NPROC:-unset} xla_flags=${XLA_FLAGS:-unset} gpu_shared=${KB_COMPUTE_GPU_SHARED:-unset}"
  lscpu | grep -E 'Model name|^CPU\(s\)'
  [ "$KIND" = gpu ] && nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
  echo "load_start=$(cat /proc/loadavg)"
} >> "$OUT/host.txt" 2>&1
run() { # label, command...
  local label=$1; shift
  local started=$SECONDS
  "$@" > "$OUT/$label.log" 2>&1
  echo "$label exit=$? seconds=$((SECONDS - started)) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"
}
RKM=reactive_nuts_candidate:nuts
PARTS=${4:-batched cold autotune warmup panel}
has() { [[ " $PARTS " == *" $1 "* ]]; }
for metric in diagonal dense; do
  has batched && run batched_$metric $PY $B/batched_jax.py "$OUT/batched_$metric.json" --metric $metric \
      --factory blackjax:nuts --factory $RKM --rounds 2 --calls "$CALLS"
  for arm in blackjax:nuts $RKM; do
    has cold && run cold_${metric}_${arm%%:*} $PY $B/batched_jax.py "$OUT/cold_${metric}_${arm%%:*}.json" --metric $metric \
        --factory $arm --rounds 1 --calls 2
  done
done
if [ "$KIND" = gpu ] && has autotune; then
  # The same batched timing without cuDNN/cuBLAS autotuning, as the determinism options set it.
  for metric in diagonal dense; do
    XLA_FLAGS=--xla_gpu_autotune_level=0 run batched_${metric}_autotune0 $PY $B/batched_jax.py \
        "$OUT/batched_${metric}_autotune0.json" --metric $metric --factory blackjax:nuts --factory $RKM \
        --rounds 2 --calls "$CALLS"
  done
fi
has warmup && run warmup_rkm $PY $B/warmup_round_jax.py "$OUT/warmup_rkm.json" --arm rkm --modules "$MODULES"
has warmup && run warmup_blackjax $PY $B/warmup_round_jax.py "$OUT/warmup_blackjax.json" --arm blackjax
has panel && run panel_diagonal $PY $B/panel_jax.py "$OUT/panel_diagonal_blackjax.json" --pair $RKM "$OUT/panel_diagonal_rkm.json"
has panel && run panel_dense $PY $B/panel_jax.py "$OUT/panel_dense_blackjax.json" --metric dense --pair $RKM "$OUT/panel_dense_rkm.json"
echo "parts='$PARTS' load_end=$(cat /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
