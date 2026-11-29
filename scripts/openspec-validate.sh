#!/usr/bin/env bash
# The one OpenSpec gate: CI runs it, cards run it, the landing runs it.
# It fails when the validator exits nonzero or prints a warning or an error.
# Under --strict a warning already fails the validator's exit; the second check
# is for a validator that changes its mind.
#
# Needs node and npx. The sandboxes have neither; run it where they exist:
#   docker exec -u hermes -w <worktree> hermes bash scripts/openspec-validate.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export NO_UPDATE_NOTIFIER=1 npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false
# Pinned: the validator's rules move between versions, and a gate that moves is not a gate.
out="$(npx -y @fission-ai/openspec@2.2.0 validate --all --strict 2>&1)"
rc=$?
printf '%s\n' "$out" | grep -v '^npm notice'
if [ "$rc" -ne 0 ]; then
  echo "openspec: FAIL (validator exit $rc)"
  exit "$rc"
fi
if printf '%s\n' "$out" | grep -qE '⚠|\[(WARNING|ERROR)\]|has issues'; then
  echo "openspec: FAIL (a warning or an error in the output)"
  exit 1
fi
echo "openspec: OK"
