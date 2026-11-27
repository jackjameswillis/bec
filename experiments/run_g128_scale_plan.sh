#!/usr/bin/env bash
# Group-scale (Bonsai g128) plan on the paper recipe (h256x2, relu, he, rank,
# sigma=0 bits, P=2048, lr=100):
#   Stage 0  equivalence probe: --scale-sigma 0 (frozen group scales at He
#            init) vs the static-scale baseline -- should track it closely
#   Stage 1  scale-sigma sweep {0.02, 0.05, 0.1, 0.2} at scale-lr 0.003
#   Stage 2  scale-lr sweep {0.001, 0.003, 0.01} at the best stage-1 sigma
# Each run skips itself if its output JSON exists. Short 500-iteration runs
# for the sweeps; extend --iterations for the winner.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/data/ste/venv/bin/python}
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "interpreter not found: $PY" >&2
  exit 2
fi
export PYTHONUNBUFFERED=1
COMMON_ES="--hidden 256 --layers 2 --scale he --activation relu --fitness loss --loss ce --sigma 0 --table-rows 0 --chunk 512 --grad-chunk 64 --pop-chunk 128 --eval-every 10 --shaping rank --population 2048 --lr 100 --seed 42"

echo "=== stage 0: sigma=0 equivalence probe (500 it) $(date) ==="
for EXTRA in "--group 0" "--group 128 --scale-sigma 0"; do
  OUT="results/es_probe_$(echo "$EXTRA" | tr ' -' '__' | tr -d ' ').json"
  if [ -f "$OUT" ]; then echo "skip $OUT"; continue; fi
  echo "--- probe: $EXTRA"
  $PY experiments/run_es.py $COMMON_ES --iterations 500 --diagnostics $EXTRA \
    --out "$OUT" || echo "FAILED probe $EXTRA"
done

echo "=== stage 1: scale-sigma sweep (500 it) $(date) ==="
for SS in 0.02 0.05 0.1 0.2; do
  OUT="results/es_h256x2_he_relu_g128_ss${SS}_slr0.003_seed42_t0_diag500.json"
  if [ -f "$OUT" ]; then echo "skip $OUT"; continue; fi
  echo "--- scale-sigma=$SS"
  $PY experiments/run_es.py $COMMON_ES --iterations 500 --diagnostics \
    --group 128 --scale-sigma "$SS" --scale-lr 0.003 --out "$OUT" \
    || echo "FAILED scale-sigma=$SS"
done

echo "=== stage 2: scale-lr sweep (500 it) $(date) ==="
BEST_SS=${BEST_SS:-0.05}
for SLR in 0.001 0.003 0.01; do
  OUT="results/es_h256x2_he_relu_g128_ss${BEST_SS}_slr${SLR}_seed42_t0_diag500.json"
  if [ -f "$OUT" ]; then echo "skip $OUT"; continue; fi
  echo "--- scale-lr=$SLR"
  $PY experiments/run_es.py $COMMON_ES --iterations 500 --diagnostics \
    --group 128 --scale-sigma "$BEST_SS" --scale-lr "$SLR" --out "$OUT" \
    || echo "FAILED scale-lr=$SLR"
done

echo "=== plan complete $(date) ==="
