#!/usr/bin/env bash
# Export the NVIDIA integration and verify it against exact upstream objects.
set -euo pipefail

W="$(cd "$(dirname "$BASH_SOURCE")/../.." && pwd)"
out="$W/patches/official"
mkdir -p "$out" "$W/tmp"
index_dir="$(mktemp -d "$W/tmp/l20-patch-index.XXXXXX")"
trap 'rm -f "$index_dir/index" "$index_dir/index.lock"; rmdir "$index_dir"' EXIT

export_patch() {
  local repo="$1" locked="$2" snapshot="$3" name="$4"
  local dir="$W/src/$repo"
  local pending="$out/$name.pending"
  local index="$index_dir/index"

  git -C "$dir" cat-file -e "$locked^{commit}"
  git -C "$dir" diff --check "$snapshot"
  git -C "$dir" diff --no-ext-diff --binary "$snapshot" -- > "$pending"
  test -s "$pending"

  rm -f "$index"
  GIT_INDEX_FILE="$index" git -C "$dir" read-tree "$locked"
  GIT_INDEX_FILE="$index" git -C "$dir" apply --cached --check \
    --whitespace=error-all "$pending"
  GIT_INDEX_FILE="$index" git -C "$dir" apply --cached \
    --whitespace=error-all "$pending"
  GIT_INDEX_FILE="$index" git -C "$dir" diff --cached --check "$locked"
  if [[ "$repo" == "InfiniOps" ]]; then
    GIT_INDEX_FILE="$index" git -C "$dir" diff --cached --quiet "$locked" -- src/base/
  fi
  local tree
  tree="$(GIT_INDEX_FILE="$index" git -C "$dir" write-tree)"
  git -C "$dir" diff --binary "$locked" "$tree" > "$pending"
  mv "$pending" "$out/$name"
  printf '%s base=%s candidate_tree=%s patch_lines=%s\n' \
    "$repo" "$locked" "$tree" "$(wc -l < "$out/$name")"
  git -C "$dir" diff --stat "$locked" "$tree" | tail -1
  sha256sum "$out/$name"
}

export_patch NineToothed 4295e9c767805b619418f9ab8d0692f186772b1b \
  4295e9c767805b619418f9ab8d0692f186772b1b ninetoothed-nvidia-official.patch
export_patch InfiniOps c81cd47117ca87bc7675c18117bb43eb25301670 \
  5079ae7 infiniops-nvidia-official.patch
export_patch InfiniLM aad7f15105ac2da588065dec4876ffcf8e84da3f \
  fad8613 infinilm-nvidia-official.patch
