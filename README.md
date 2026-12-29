# oma-ai-deploy

Get a local AI running on a fresh Omarchy install: **detect hardware → pick a vetted
model from the GPU whitelist → deploy with Lemonade Server → verify → wire up Pi
(or Hermes)**. Built for Linux beginners; everything runs locally — no cloud, no API keys.

**Download page:** <https://attpack.github.io/oma-ai-deploy-dist/>

> This is the **public distribution** repository (download page + installer).
> Development happens in a private repo.

## Install

```bash
curl -fsSL https://attpack.github.io/oma-ai-deploy-dist/install.sh | bash
```

This fetches the tool, sets up its environment, and **starts the guided deploy
automatically** — no second command. The deploy detects your hardware, then you
pick one of **two model backends**:

1. **oma-ai default** — installs Lemonade Server and pulls a whitelisted model
   for your GPU (explicit VRAM fit, fully tested).
2. **Omarchy recipe** — uses `omarchy-models`, Omarchy's built-in local-model
   system. It picks the best model for your machine and checks VRAM/RAM fit for
   you — no AI knowledge needed.

Either way it verifies real inference and wires up a coding agent. It pauses
before making system changes and reminds you to take an `omarchy-snapshot`
checkpoint first. (The two backends each want a full GPU on small cards — they
are alternatives, not a pair.)

To run the deploy again later (or rewire your agent):

```bash
cd ~/oma-ai-deploy
bash scripts/smoke.sh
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

1. `oma-ai detect` — reports your GPU, VRAM, RAM, and OS.
2. You pick a backend: the curated whitelist (Lemonade Server), or Omarchy's
   own `omarchy-models` system (picks + fits the model for you).
3. Deploys the model (whitelist pull, or `omarchy models use best text`).
4. Verifies the server is answering and runs a quick inference test.
5. Wires up a coding agent (Pi or Hermes) against your local model.

## Layout

```
src/oma_ai/        the oma-ai CLI (detect, whitelist, lemonade, omarchy_models, cli)
scripts/smoke.sh   guided end-to-end deploy (backend choice + deploy steps)
scripts/wire-agent.sh  (re-)wire Pi / Hermes to the local model
docs/deploy-notes.md   platform quirks found on real hardware
```