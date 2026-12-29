#!/usr/bin/env bash
#
# oma-ai-deploy installer
# ---------------------------------------------------------------------------
# Get a local AI running on a fresh Omarchy Linux install. This script fetches
# the tool and sets up its Python environment. It does NOT change your system —
# the actual deploy (hardware detection, Lemonade Server, model, agent wiring)
# is a separate, guided, interactive step you run afterwards.
#
# Usage:
#   curl -fsSL https://attpack.github.io/oma-ai-deploy-dist/install.sh | bash
#
# Environment overrides:
#   OMA_AI_INSTALL_DIR   where to place the tool   (default: ~/oma-ai-deploy)
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_URL="https://github.com/attpack/oma-ai-deploy-dist.git"
INSTALL_DIR="${OMA_AI_INSTALL_DIR:-$HOME/oma-ai-deploy}"

say() { printf '\n==> %s\n' "$1"; }

say "Checking prerequisites"
command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
command -v git  >/dev/null 2>&1 || { echo "git is required (install with: sudo pacman -S git)" >&2; exit 1; }

# uv (Python environment manager) — install it if this machine doesn't have it.
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv (Python environment manager)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { echo "uv could not be installed" >&2; exit 1; }

say "Fetching oma-ai-deploy into $INSTALL_DIR"
if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull --ff-only
elif [ -e "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null)" ]; then
  echo "$INSTALL_DIR exists and is not empty (and is not a git checkout)." >&2
  echo "Remove it, or set OMA_AI_INSTALL_DIR to another path." >&2
  exit 1
else
  git clone "$REPO_URL" "$INSTALL_DIR"
fi

say "Setting up the Python environment"
cd "$INSTALL_DIR"
uv sync

say "Verifying the CLI"
if uv run oma-ai --help >/dev/null 2>&1; then
  echo "oma-ai CLI OK"
else
  echo "CLI verification failed" >&2
  exit 1
fi

cat <<EOF

Installation complete.

To deploy local AI on this machine, run the guided setup:

    cd $INSTALL_DIR
    bash scripts/smoke.sh

It detects your hardware, installs Lemonade Server, pulls a whitelisted model
for your GPU, verifies real inference, and wires up a coding agent (Pi/Hermes).
It pauses before making system changes and reminds you to take an
omarchy-snapshot checkpoint first.

Download page + docs: https://attpack.github.io/oma-ai-deploy-dist/

EOF