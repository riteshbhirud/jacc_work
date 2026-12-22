#!/bin/bash
# usage: patched_jacc.sh <new dir> <backend>
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
rev=$(sed -n 's/^JACC = {.*rev = "\([0-9a-f]*\)".*/\1/p' "$here/envs/threads/Project.toml")
base=$here/envs/$2
[ -n "$1" ] && [ ! -e "$1" ] || { echo "give a directory that does not exist yet"; exit 1; }
[ -n "$2" ] && [ -f "$base/Project.toml" ] || { echo "no such backend: $2"; exit 1; }
[ -n "$rev" ] || { echo "no JACC revision in envs/threads/Project.toml"; exit 1; }
git clone -q https://github.com/JuliaGPU/JACC.jl "$1"
dir=$(cd "$1" && pwd)
git -C "$dir" checkout -q "$rev"
git -C "$dir" apply "$here/patches/jacc-parallel-scan.patch"
mkdir -p "$base-patched"
cp "$base/LocalPreferences.toml" "$base-patched/"
sed "s#^JACC = {.*#JACC = {path = \"$dir\"}#" "$base/Project.toml" > "$base-patched/Project.toml"
grep -qF "path = \"$dir\"" "$base-patched/Project.toml" || { echo "could not point $2-patched at $dir"; exit 1; }
echo "patched JACC $rev is in $dir; use --project=envs/$2-patched"
