# oma-ai-deploy

Get a local AI running on a fresh Omarchy install: **detect hardware → pick a vetted
model from the GPU whitelist → deploy with Lemonade Server → verify → wire up Pi
(or Hermes)**. Built for Linux beginners; everything runs locally — no cloud, no API keys.

**Download page:** <https://attpack.github.io/oma-ai-deploy-dist/>

> This is the **public distribution** repository (download page + installer).
> Development happens in a private repo.

## Install

On a brand-new machine, update Omarchy first (it creates a restore point
automatically), then run the installer:

```bash
omarchy update
curl -fsSL https://attpack.github.io/oma-ai-deploy-dist/install.sh | bash
```

This fetches the tool, sets up its environment, and **starts the guided wizard
automatically** — no second command. The wizard detects your hardware, installs
Lemonade Server, downloads a vetted model for your GPU (sized so it fits your
memory), and verifies real inference. It pauses before making system changes and
reminds you to take an `omarchy-snapshot` checkpoint first. Nothing is
downloaded until you've chosen a model.

When the wizard finishes, it points you at Omarchy's menus to wire up your
coding agent (Pi or Hermes).

To run the wizard again later:

```bash
cd ~/oma-ai-deploy
uv run oma-ai wizard
```

## Requirements

- Omarchy Linux (Arch-based)
- A supported AMD GPU (see below)
- ~20 GB free disk for the model
- Internet connection

## Supported GPUs

| GPU | Backend | Notes |
|---|---|---|
| AMD RX 9070 XT (gfx1201) | Vulkan | ~104 tok/s on Qwen3-8B |

Want your GPU added? The whitelist is curated — [open an issue](https://github.com/attpack/oma-ai-deploy-dist/issues)
with your GPU model and we'll evaluate it.

## What it does

1. The wizard runs `oma-ai detect` — reports your GPU, VRAM, RAM, and OS.
2. Installs Lemonade Server (pausing at a snapshot gate before any change).
3. Downloads a vetted model for your GPU from the curated whitelist (sized so
   it fits your memory) — nothing is pulled until you've chosen.
4. Verifies the server is answering and runs a quick inference test.
5. Points you at Omarchy's menus to wire up your coding agent (Pi or Hermes).

## Layout

```
src/oma_ai/        the oma-ai CLI (detect, whitelist, lemonade, omarchy_models, cli)
scripts/smoke.sh   guided end-to-end deploy (backend choice + deploy steps)
scripts/wire-agent.sh  (re-)wire Pi / Hermes to the local model
docs/deploy-notes.md   platform quirks found on real hardware
```