#!/usr/bin/env bash
# Installs the dependencies of a fresh git worktree, so that scripts/check.sh can run in it.
#
# Usage: scripts/worktree-setup.sh [branch]
#
# The herdr-agent-pool plugin runs it in each new development worktree and before each merge
# verification. The argument is not used. It installs VeraGrid's requirements.txt into .venv;
# pytest.ini puts src on the path, so the packages themselves are not installed.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
