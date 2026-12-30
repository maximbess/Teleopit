#!/usr/bin/env bash
# Push committed changes, then copy the repository-root .env separately over SSH.
# A fresh SSH session is opened first. The remote checkout is marked as a
# git safe.directory, then the remote repo is set to
# receive.denyCurrentBranch=updateInstead before the push, so a
# fast-forward updates the branch that is checked out there.
# Usage:
#   scripts/push.sh
#   scripts/push.sh --no-env
#   scripts/push.sh root@host:/path/to/Teleopit --port 34211
set -euo pipefail

REMOTE="root@172.16.78.10:/vladyslavdenysiuk/Teleopit"
PORT="34211"
COPY_ENV=1
if [[ $# -gt 0 && "$1" != --* ]]; then
  REMOTE="${1%/}"
  shift
fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="${2:-}"; shift 2 ;;
    --no-env) COPY_ENV=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$REMOTE" != *:* ]]; then
  echo "remote must be user@host:/path/to/Teleopit" >&2
  exit 2
fi
if [[ -z "$PORT" ]]; then
  echo "missing --port" >&2
  exit 2
fi

REMOTE_HOST="${REMOTE%%:*}"
REMOTE_ROOT="${REMOTE#*:}"
if [[ "${REMOTE_ROOT}" != /* || "${REMOTE_ROOT}" == *"'"* ]]; then
  echo "remote path must be absolute and contain no single quotes" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

if git cat-file -e HEAD:.env 2>/dev/null; then
  echo "Refusing to push a committed .env" >&2
  exit 1
fi
if (( COPY_ENV )); then
  if [[ -L .env || ( -e .env && ! -f .env ) ]]; then
    echo "Refusing to upload a symlink or non-regular .env" >&2
    exit 1
  elif [[ ! -e .env ]]; then
    echo "No local .env found; leaving remote .env unchanged."
    COPY_ENV=0
  elif [[ ! -r .env ]]; then
    echo "Cannot read local .env" >&2
    exit 1
  elif [[ ! -s .env ]] || printf 'DEEPSEEK_API_KEY=\n' | cmp -s - .env; then
    echo "Local .env is empty or unconfigured; leaving remote .env unchanged."
    COPY_ENV=0
  fi
fi

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" == "HEAD" ]]; then
  echo "detached HEAD; check out a branch before pushing" >&2
  exit 2
fi

CONTROL_PATH="/tmp/teleopit-push-${UID}-%C"
SSH_OPTIONS=(
  -p "${PORT}"
  -o ControlMaster=auto
  -o ControlPersist=600
  -o "ControlPath=${CONTROL_PATH}"
)

# Drop a previous multiplexed session so this run authenticates again.
ssh "${SSH_OPTIONS[@]}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true

echo "Opening a fresh connection to ${REMOTE_HOST} port ${PORT}"
ssh "${SSH_OPTIONS[@]}" -fN "${REMOTE_HOST}"

echo "Marking ${REMOTE_ROOT} as a safe directory on ${REMOTE_HOST}"
ssh "${SSH_OPTIONS[@]}" "${REMOTE_HOST}" \
  "git config --global --get-all safe.directory 2>/dev/null | grep -Fxq '${REMOTE_ROOT}' || git config --global --add safe.directory '${REMOTE_ROOT}'"

echo "Setting receive.denyCurrentBranch=updateInstead in ${REMOTE_ROOT}"
ssh "${SSH_OPTIONS[@]}" "${REMOTE_HOST}" \
  "git -C '${REMOTE_ROOT}' config receive.denyCurrentBranch updateInstead"

echo "Pushing ${BRANCH} to ${REMOTE_HOST}:${REMOTE_ROOT}"
git -c core.sshCommand="ssh ${SSH_OPTIONS[*]}" \
  push "ssh://${REMOTE_HOST}:${PORT}${REMOTE_ROOT}" "HEAD:${BRANCH}"

if (( COPY_ENV )); then
  echo "Copying .env to ${REMOTE_HOST}:${REMOTE_ROOT} over SSH"
  # Stream bytes on stdin. Replace the old file only after a complete transfer.
  size=$(wc -c < .env | tr -d '[:space:]')
  ssh "${SSH_OPTIONS[@]}" -T "${REMOTE_HOST}" "
    set -eu
    cd '${REMOTE_ROOT}'
    umask 077
    test ! -L .env && test ! -d .env || exit 1
    tmp=\$(mktemp .env.XXXXXXXX)
    trap 'rm -f -- \"\$tmp\"' EXIT
    cat > \"\$tmp\"
    test \"\$(wc -c < \"\$tmp\")\" -eq ${size}
    chmod 600 \"\$tmp\"
    mv -f \"\$tmp\" .env
  " < .env
fi
