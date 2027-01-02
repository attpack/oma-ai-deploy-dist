#!/usr/bin/env bash
#
# oma-ai-deploy installer
# ---------------------------------------------------------------------------
# Get a local AI running on a fresh Omarchy Linux install. This script fetches
# the tool, sets up its Python environment, then hands off to the guided wizard
# (oma-ai wizard) — the first-run experience. The wizard walks you through
# hardware detection, Lemonade Server, model download and verification, pausing
# at a snapshot gate before any system change. At the end the wizard wires your
# coding agent(s) (Pi / Hermes) to the local model itself and shows how to
# launch them — no Omarchy-menu detour.
#
# On a factory-fresh machine, run `omarchy update` FIRST (it snapshots
# automatically), then run this installer.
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
  # Existing checkout — only update it if it really is this project's repo, so
  # we never pull over (or fail cryptically on) an unrelated directory.
  current_origin="$(git -C "$INSTALL_DIR" remote get-url origin 2>/dev/null || true)"
  if [ "$current_origin" != "$REPO_URL" ]; then
    echo "ERROR: $INSTALL_DIR already exists, but it is not a checkout of the" >&2
    echo "       oma-ai-deploy distribution repository." >&2
    if [ -n "$current_origin" ]; then
      echo "       Its git remote is currently: $current_origin" >&2
    fi
    echo "       Remove it with:  rm -rf $INSTALL_DIR" >&2
    echo "       ...then re-run this installer (or set OMA_AI_INSTALL_DIR to" >&2
    echo "       install somewhere else)." >&2
    exit 1
  fi
  echo "Existing install found — updating to the latest version."
  git -C "$INSTALL_DIR" checkout -q main 2>/dev/null || true
  if ! git -C "$INSTALL_DIR" pull --ff-only origin main; then
    echo "WARNING: local changes blocked a fast-forward. Resetting $INSTALL_DIR" >&2
    echo "         to the released version (any local edits there are lost)." >&2
    git -C "$INSTALL_DIR" reset --hard -q origin/main
  fi
elif [ -e "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null)" ]; then
  echo "ERROR: $INSTALL_DIR exists and is not empty, but is not a git checkout." >&2
  echo "       Remove it, or set OMA_AI_INSTALL_DIR to another path." >&2
  exit 1
else
  git clone -q "$REPO_URL" "$INSTALL_DIR"
  git -C "$INSTALL_DIR" checkout -q main 2>/dev/null || true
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

# Hand off to the interactive wizard, so the user goes straight from the curl
# command into the guided setup — no second command to run.
#
# The wizard (oma-ai wizard) is a Textual TUI: it needs a real terminal for
# keyboard input and full-screen rendering, and it paints its UI to stderr.
# `curl | bash` occupies stdin with the script text, so re-attach stdin to the
# controlling terminal (/dev/tty); stderr is already the terminal, which is
# exactly where the wizard draws. `uv run oma-ai` must run inside the install
# directory. If there's no terminal to read from (scripted/CI run), print the
# command instead of hanging.
echo
echo "Install complete — starting the guided AI setup (the wizard)."
if [ -t 0 ]; then
  cd "$INSTALL_DIR" && exec uv run oma-ai wizard
elif ( : </dev/tty ) 2>/dev/null; then
  # `curl | bash` left stdin on the script pipe, but a real terminal exists:
  # hand stdin over to it so the wizard's keyboard input works. The probe runs
  # in a subshell with its own stderr silenced, so it neither prints an error
  # nor redirects THIS shell's stderr.
  cd "$INSTALL_DIR" && exec uv run oma-ai wizard </dev/tty
else
  printf '\nStart the guided setup with:\n\n    cd %s && uv run oma-ai wizard\n\n' "$INSTALL_DIR"
fi