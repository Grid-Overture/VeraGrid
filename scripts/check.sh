#!/usr/bin/env bash
# The local check of a change: VeraGrid's short-circuit tests. Its exit code is the verdict, and
# it changes no tracked file.
#
# Usage: scripts/check.sh
#
# The fork's GitHub CI runs the same on every pull request, and it is the merge gate; this check
# is what a development agent runs before opening its pull request. Run scripts/worktree-setup.sh
# first.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest src/tests/ShortCircuit -q -p no:cacheprovider
