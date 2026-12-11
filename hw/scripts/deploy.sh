#!/usr/bin/env bash
# Copy files to the PYNQ-Z2, or its results back (SPEC.md, Tasks 9.1 and 9.5).
#
#   hw/scripts/deploy.sh push [-n] MANIFEST
#   hw/scripts/deploy.sh pull [-n] USER@HOST REMOTE_DIR LOCAL_DIR
#
# push copies what MANIFEST lists (written by `seizure deploy-manifest`, run by
# `make deploy`): a first line "# target<TAB>USER@HOST<TAB>DEPLOY_DIR", then one line per
# item, "LOCAL_PATH<TAB>REMOTE_PATH", the remote path relative to DEPLOY_DIR. A folder
# replaces the remote folder of the same path. pull copies REMOTE_DIR's contents into
# LOCAL_DIR.
#
# Logins use SSH keys only (the HUMAN set them up in Phase 0 with ssh-copy-id): ssh runs
# with BatchMode=yes, so it never asks for a password and none is ever stored. rsync is
# used where both ends have it, else scp (decisions D85), which cannot remove files that
# were deleted locally. -n prints the commands instead of running them.
set -euo pipefail

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
RSYNC_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
SAFE='^[A-Za-z0-9._/-]+$'
DRY=0

die() { echo "deploy.sh: $*" >&2; exit 2; }

usage() { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

run() {
  if [[ $DRY == 1 ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

check_login() {
  [[ $DRY == 1 ]] && return 0
  ssh "${SSH_OPTS[@]}" "$1" true || die "cannot log in to $1 with an SSH key. \
Set up key login once (HUMAN, Phase 0): ssh-copy-id $1"
}

# rsync on both ends? In a dry run, assume so.
both_rsync() {
  [[ $DRY == 1 ]] && return 0
  command -v rsync >/dev/null 2>&1 && ssh "${SSH_OPTS[@]}" "$1" 'command -v rsync' >/dev/null 2>&1
}

push() {
  local manifest=$1 tag target dest local remote
  [[ -f $manifest ]] || die "no manifest $manifest"
  IFS=$'\t' read -r tag target dest < "$manifest" || die "empty manifest $manifest"
  [[ $tag == "# target" ]] || die "$manifest does not start with a # target line"
  [[ $target =~ ^[A-Za-z0-9._-]+@[A-Za-z0-9._:-]+$ ]] || die "bad target $target"
  [[ $dest =~ $SAFE && $dest == /* ]] || die "bad deploy folder $dest"
  local -a locals=() remotes=() dirs=()
  while IFS=$'\t' read -r local remote; do
    [[ -z $local || $local == \#* ]] && continue
    [[ -e $local ]] || die "no $local"
    [[ $remote =~ $SAFE && $remote != *..* ]] || die "bad remote path $remote"
    locals+=("$local")
    remotes+=("$remote")
    dirs+=("$dest/$(dirname "$remote")")
  done < <(tail -n +2 "$manifest")
  (( ${#locals[@]} )) || die "$manifest lists nothing to copy"
  check_login "$target"
  run ssh "${SSH_OPTS[@]}" "$target" "mkdir -p $(printf '%s\n' "${dirs[@]}" | sort -u | tr '\n' ' ')"
  local i tool=scp
  both_rsync "$target" && tool=rsync
  echo "deploy.sh: copying ${#locals[@]} items to $target:$dest with $tool" >&2
  for i in "${!locals[@]}"; do
    local="${locals[$i]}" remote="${remotes[$i]}"
    if [[ $tool == rsync && -d $local ]]; then
      run rsync -a --delete --exclude=__pycache__ --exclude=.DS_Store --exclude='*.pyc' \
        -e "$RSYNC_SSH" "$local/" "$target:$dest/$remote/"
    elif [[ $tool == rsync ]]; then
      run rsync -a -e "$RSYNC_SSH" "$local" "$target:$dest/$remote"
    elif [[ -d $local ]]; then
      [[ $(basename "$local") == "$(basename "$remote")" ]] || die "scp copies $local only to a \
folder of the same name, not $remote"
      run scp -rp "${SSH_OPTS[@]}" "$local" "$target:$dest/$(dirname "$remote")/"
    else
      run scp -p "${SSH_OPTS[@]}" "$local" "$target:$dest/$remote"
    fi
  done
  echo "deploy.sh: done; on the board: cd $dest" >&2
}

pull() {
  local target=$1 remote=$2 local=$3
  [[ $target =~ ^[A-Za-z0-9._-]+@[A-Za-z0-9._:-]+$ ]] || die "bad target $target"
  [[ $remote =~ $SAFE && $remote == /* ]] || die "bad remote folder $remote"
  check_login "$target"
  run mkdir -p "$local"
  if both_rsync "$target"; then
    run rsync -a -e "$RSYNC_SSH" "$target:$remote/" "$local/"
  else
    run scp -rp "${SSH_OPTS[@]}" "$target:$remote/*" "$local/"
  fi
}

mode=${1:-}
(( $# )) && shift
if [[ ${1:-} == -n ]]; then
  DRY=1
  shift
fi
case $mode in
  push) (( $# == 1 )) || usage; push "$1" ;;
  pull) (( $# == 3 )) || usage; pull "$1" "$2" "$3" ;;
  *) usage ;;
esac
