#!/usr/bin/env bash
set -u
ROOT=/root/autodl-tmp/psmil_bracs7_seed2024
RUNROOT="$ROOT/runs/max_mismatch_seeds2073_2077_predeclared_20261216"
PY="$ROOT/venv_reg/bin/python"
RUNNER="$ROOT/run_from_config_max_mismatch.py"
STATUS="$RUNROOT/training_status.tsv"
mkdir -p "$RUNROOT/logs"
printf 'seed\tvariant\tstatus\texit_code\tstarted_utc\tfinished_utc\tlog\n' > "$STATUS"
run_one() {
  local seed="$1" variant="$2"
  local out="$RUNROOT/${variant}_seed${seed}_fold0"
  local log="$RUNROOT/logs/${variant}_seed${seed}_fold0.log"
  local start finish code state
  if [ -e "$out" ]; then echo "REFUSED existing output $out" >> "$RUNROOT/launcher.log"; return 98; fi
  start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '%s\t%s\tSTARTED\t\t%s\t\t%s\n' "$seed" "$variant" "$start" "$log" >> "$STATUS"
  if "$PY" "$RUNNER" --variant "$variant" --seed "$seed" --run-dir "$out" > "$log" 2>&1; then code=0; else code=$?; fi
  finish=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  if [ "$code" -eq 0 ]; then state=COMPLETED; else state=FAILED; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$seed" "$variant" "$state" "$code" "$start" "$finish" "$log" >> "$STATUS"
  echo "$seed $variant $state exit=$code finish=$finish"
  return "$code"
}
failures=0
for seed in 2073 2074 2075 2076 2077; do
  for variant in max_mismatch no_semantic_modulation; do
    run_one "$seed" "$variant" || failures=$((failures+1))
  done
done
printf 'batch finished failures=%s utc=%s\n' "$failures" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit "$((failures>0))"