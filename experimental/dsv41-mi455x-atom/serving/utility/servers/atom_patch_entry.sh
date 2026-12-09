#!/usr/bin/env bash
set -euo pipefail

declare -A ROOTS=(
  [aiter]=/app/aiter
  [atom]=/app/ATOM
  [atom_endpoint]=/app/ATOM
  [mori]=/app/mori
)
ALLOW=/opt/atom_patches/SUPERSEDED

log() { echo "==> [atom-patch] $*"; }

superseded() {
  [[ -f "${ALLOW}" ]] && grep -qE "^${1}[[:space:]]+${2}([[:space:]]|$)" "${ALLOW}"
}

patch_title() {
  awk '/^diff --git/{exit} NF{print; exit}' "$1"
}

log "image recipe: $(grep -m1 -E '^Retained changes' /app/endpoints-recipe-dsv41/README.md 2>/dev/null || echo 'no recipe README')"
shopt -s nullglob
n_applied=0 n_present=0 n_superseded=0 n_failed=0
for tree in aiter atom atom_endpoint mori; do
  root="${ROOTS[${tree}]}"
  if [[ ! -d "${root}/.git" ]]; then
    log "FAILED: ${root} is not a git checkout"
    exit 1
  fi
  patches=(/opt/atom_patches/"${tree}"/*.patch)
  ((${#patches[@]})) || continue
  log "tree ${tree}: ${root} HEAD $(git -C "${root}" rev-parse --short=12 HEAD), $(git -C "${root}" status --porcelain | wc -l) files differ from HEAD in the image"
  for p in "${patches[@]}"; do
    name="$(basename "${p}")"
    id="${tree}/${name}"
    sha="$(sha256sum "${p}" | cut -c1-16)"
    title="$(patch_title "${p}")"
    if git -C "${root}" apply --check "${p}" 2>/dev/null; then
      git -C "${root}" apply "${p}"
      log "APPLIED    ${id} sha256:${sha} -- ${title:-no description}"
      n_applied=$((n_applied + 1))
      continue
    fi
    if git -C "${root}" apply --reverse --check "${p}" 2>/dev/null; then
      log "PRESENT    ${id} sha256:${sha} (already in the image) -- ${title:-no description}"
      n_present=$((n_present + 1))
      continue
    fi
    bad=0 files_applied=0 files_present=0 files_superseded=0
    while read -r f; do
      if git -C "${root}" apply --check --include="${f}" "${p}" 2>/dev/null; then
        git -C "${root}" apply --include="${f}" "${p}"
        files_applied=$((files_applied + 1))
      elif git -C "${root}" apply --reverse --check --include="${f}" "${p}" 2>/dev/null; then
        files_present=$((files_present + 1))
      elif superseded "${id}" "${f}"; then
        log "  ${id}: ${f} superseded by the image ($(grep -E "^${id}[[:space:]]+${f}" "${ALLOW}" | cut -d' ' -f3-))"
        files_superseded=$((files_superseded + 1))
      else
        log "  ${id}: ${f} matches neither the patch nor its reverse"
        bad=1
      fi
    done < <(awk '/^diff --git /{sub(/^a\//, "", $3); print $3}' "${p}")
    if ((bad)); then
      log "FAILED     ${id} sha256:${sha} -- ${title:-no description}"
      n_failed=$((n_failed + 1))
    else
      log "PRESENT    ${id} sha256:${sha} (${files_present} files in the image, ${files_applied} applied now, ${files_superseded} superseded) -- ${title:-no description}"
      n_superseded=$((n_superseded + 1))
    fi
  done
done

log "summary: ${n_applied} applied, ${n_present} already in the image, ${n_superseded} present with superseded files, ${n_failed} failed"
if ((n_failed)); then
  log "refusing to start the server with a patch that did not apply"
  exit 1
fi

exec "$@"
