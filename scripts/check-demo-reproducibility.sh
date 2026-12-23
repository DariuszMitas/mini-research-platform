#!/usr/bin/env bash
# Run the demo twice from empty databases and compare the exported runs of all four
# experiments without identifiers and timestamps. Exits 1 if the exports differ.
# MRP_DEMO_SPEED applies to the second execution only (default 0); the first always
# runs at 0, so the check also shows that results do not depend on the demo speed.
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

run_demo() {
  local dir=$1 speed=$2
  env -u MRP_DB MRP_MODE=demo MRP_DATA_DIR="$dir" MRP_DEMO_SPEED="$speed" \
    uv run --quiet mrp demo --no-serve > "$dir.log"
  for id in 1 2 3 4; do
    env -u MRP_DB MRP_MODE=demo MRP_DATA_DIR="$dir" \
      uv run --quiet mrp export "$id" --format csv --stable >> "$dir.csv"
  done
}

run_demo "$work/first" 0
run_demo "$work/second" "${MRP_DEMO_SPEED:-0}"

sha256sum "$work/first.csv" "$work/second.csv" | sed "s|$work/||"
if cmp -s "$work/first.csv" "$work/second.csv"; then
  echo "Demo exports are byte-identical ($(wc -c < "$work/first.csv") bytes)."
else
  diff "$work/first.csv" "$work/second.csv" | head -20
  echo "Demo exports differ." >&2
  exit 1
fi
