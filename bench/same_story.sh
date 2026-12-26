#!/usr/bin/env bash
# Checks that llama2.hs and llama2.c write the same text with the 15M model.
# Usage: bench/same_story.sh path/to/llama2 path/to/run
set -euo pipefail

haskell=$1
c=$2
model=data/stories15M.bin
prompt="In that little town"

for temperature in 0 0.8; do
  expected=$("$c" "$model" -z data/tokenizer.bin -n 100 -t "$temperature" -p 0.9 -s 123 -i "$prompt" 2>/dev/null)
  for threads in 1 2; do
    # Leaves out the opening marker and the timing
    actual=$("$haskell" --model-file "$model" --threads "$threads" --steps 100 --temperature "$temperature" \
      --top-p 0.9 --seed 123 "$prompt" | sed -e 1d -e '/^duration:/d')
    if [ -z "$expected" ] || [ "$actual" != "$expected" ]; then
      echo "Different text with temperature $temperature and $threads thread(s):"
      diff <(echo "$expected") <(echo "$actual") || true
      exit 1
    fi
    echo "Same text with temperature $temperature and $threads thread(s)"
  done
done
