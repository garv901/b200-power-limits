# Helpers for the EP job scripts. Source after env.sh and gpus.sh, with $OUT set.
# step NAME CMD...: runs CMD, full output to $OUT/logs/NAME.log, progress lines ([hh:mm:ss] ...) live to stdout.
# On failure it prints the last error lines and exits the job (no later step runs on a GPU that may be bad).
step() {
  local name=$1; shift
  mkdir -p "$OUT/logs"
  local log="$OUT/logs/$name.log" t=$SECONDS
  echo "== $name"
  "$@" > "$log" 2>&1 < /dev/null &
  local pid=$!
  tail -n +1 --pid=$pid -f "$log" | grep --line-buffered -E '^\[[0-9:]+\]|^(allreduce|ok|FAIL)'
  wait $pid; local rc=$?
  echo "rc=$rc ($((SECONDS - t)) s)"
  if [ $rc -ne 0 ]; then
    echo "!! $name failed; last errors:"
    grep -E 'Error|error|Xid|NVLink|what\(\)' "$log" | grep -v '^W1' | sort | uniq -c | sort -rn | head -8
    nvidia-smi --query-gpu=index,pci.bus_id,power.draw --format=csv,noheader
    exit $rc
  fi
}
