#!/bin/bash
# usage: assemble_ptx.sh <dir> [arch]
dir=$1; arch=${2:-sm_90}; bad=0; n=0
while IFS= read -r f; do
  n=$((n + 1))
  if ! out=$(ptxas -arch "$arch" -v "$f" -o /dev/null 2>&1); then
    bad=$((bad + 1)); echo "FAILED $f"; echo "$out" | head -5
  elif [ -n "$VERBOSE" ]; then
    echo "$(basename "$f" .ptx): $(echo "$out" | grep -m1 -o 'Used .*')"
  fi
done < <(find "$dir" -name '*.ptx' | sort -V)
echo "$n files assembled for $arch, $bad failed"
[ "$bad" -eq 0 ] && [ "$n" -gt 0 ]
