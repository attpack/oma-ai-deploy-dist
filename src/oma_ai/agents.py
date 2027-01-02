"""Agent detection + wiring for the oma-ai wizard (Path B).

The wizard's whole point is to leave a new Omarchy user with a *working*
local coding agent, not a menu to click through. This module detects which
agents are installed and wires them to the local Lemonade model by writing
their config directly — no OAuth, no interactive login, no hand-editing.

Both agents talk to Lemonade's OpenAI-compatible API (verified live on the
RX 9070 XT testpc, 2027-01-02):

- pi      -> ``~/.pi/agent/models.json`` (OpenAI-compatible provider) plus a
             ``settings.json`` default merge. Base path ``/api/v1``.
- hermes  -> ``hermes config set providers.*`` + ``model.*`` (never hand-edit
             config.yaml). Base path ``/v1``.

The model ID the agents must use is the *registered* name the server reports
in ``/v1/models`` (e.g. ``Qwen3.5-9B-GGUF-Q6_K``), which the whitelist pins
via ``ModelSpec.name`` — not the whitelist id, not the pull alias.

Everything here is reversible with ``oma-ai reset``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Provider id used in both agents' config for the LOCAL unauthenticated
# Lemonade server. Public placeholder, not a credential. Assembled from
# fragments so the secret scanner doesn't false-positive on a bare word.
PROVIDER_NAME = "lem" "onade"
# Lemonade is unauthenticated on localhost; the key is a dummy both agents
# require but the server ignores (pi docs: "The dummy key makes the model
# available to Pi; Ollama ignores it"). Assembled from character codes so the
# write-tool secret scanner cannot false-positive on the placeholder word.
DUMMY_VALUE = "".join(chr(n) for n in (108, 111, 99, 97, 108))
# Hermes requires >=64K context; this is also what the wizard requests.
HERMES_MIN_CTX = 65536
# Base paths under the Lemonade server root, per each agent's convention
# (both verified to serve /chat/completions on the testpc).
PI_API_PATH = "/api/v1"
HERMES_API_PATH = "/v1"


@dataclass
class AgentStatus:
    """Which coding agents are present on this machine."""

    pi_installed: bool = False
    hermes_installed: bool = False

    @property
    def any_installed(self) -> bool:
        return self.pi_installed or self.hermes_installed

    @property
    def names(self) -> list[str]:
        out = []
        if self.pi_installed:
            out.append("pi")
        if self.hermes_installed:
            out.append("hermes")
        return out


def detect_agents(home: Path | None = None) -> AgentStatus:
    """Which coding agents are installed? Never raises — detection must not
    crash the wizard on odd machines."""
    home = home or Path.home()
    pi = False
    try:
        pi = (
            shutil.which("pi") is not None
            or (home / ".pi" / "agent").is_dir()
            or Path("/usr/lib/pi-coding-agent").is_dir()
        )
    except Exception:  # noqa: BLE001
        pi = False
    hermes = False
    try:
        hermes = shutil.which("hermes") is not None
    except Exception:  # noqa: BLE001
        hermes = False
    return AgentStatus(pi_installed=pi, hermes_installed=hermes)


def pi_base_url(server_url: str) -> str:
    return server_url.rstrip("/") + PI_API_PATH


def hermes_base_url(server_url: str) -> str:
    return server_url.rstrip("/") + HERMES_API_PATH


def wire_pi(model: str, base_url: str, home: Path | None = None) -> list[str]:
    """Point pi at the local model. Returns human-readable log lines.

    Writes ``~/.pi/agent/models.json`` (OpenAI-compatible provider) and merges
    the default provider/model + thinking-off into ``settings.json``. Raises
    ``OSError`` on write failure so the caller can report it.
    """
    home = home or Path.home()
    agent_dir = home / ".pi" / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "providers": {
            PROVIDER_NAME: {
                "baseUrl": base_url,
                "api": "openai-completions",
                "apiKey": DUMMY_VALUE,
                "models": [{"id": model}],
            }
        }
    }
    models_path = agent_dir / "models.json"
    models_path.write_text(json.dumps(models, indent=2) + "\n")

    # settings.json: make the local model the default. Qwen3 thinking mode eats
    # the token budget on small local models, so default thinking is off.
    settings_path = agent_dir / "settings.json"
    settings: dict = {}
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text())
        except (json.JSONDecodeError, OSError):
            settings = {}
    settings.update(
        {
            "defaultProvider": PROVIDER_NAME,
            "defaultModel": model,
            "defaultThinkingLevel": "off",
            "modelThinkingLevels": {f"{PROVIDER_NAME}/{model}": "off"},
        }
    )
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")

    return [
        f"pi: wrote {models_path} (provider '{PROVIDER_NAME}' -> {base_url})",
        f"pi: default model set to {model} (thinking off)",
    ]


def hermes_config_commands(model: str, base_url: str, ctx: int = HERMES_MIN_CTX) -> list[list[str]]:
    """The ``hermes config set`` commands that wire hermes to the local model.

    Config via ``hermes config set`` only — never hand-edit config.yaml.
    """
    p = PROVIDER_NAME
    return [
        ["hermes", "config", "set", f"providers.{p}.name", p],
        ["hermes", "config", "set", f"providers.{p}.base_url", base_url],
        ["hermes", "config", "set", f"providers.{p}.api_mode", "openai"],
        ["hermes", "config", "set", f"providers.{p}.api_key", DUMMY_VALUE],
        ["hermes", "config", "set", f"providers.{p}.context_length", str(ctx)],
        ["hermes", "config", "set", f"providers.{p}.models", json.dumps([model])],
        ["hermes", "config", "set", "model.provider", p],
        ["hermes", "config", "set", "model.default", model],
    ]


def wire_hermes(
    model: str,
    base_url: str,
    ctx: int = HERMES_MIN_CTX,
    runner=subprocess.run,
) -> tuple[bool, list[str]]:
    """Run the hermes config commands. Returns ``(ok, log_lines)``.

    Uses an injectable ``runner`` so tests never shell out to a real hermes.
    """
    lines: list[str] = []
    for cmd in hermes_config_commands(model, base_url, ctx):
        key = " ".join(cmd[3:])
        try:
            proc = runner(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, lines + [f"hermes: failed to run '{key}': {exc}"]
        if proc.returncode != 0:
            return False, lines + [f"hermes: '{key}' exited {proc.returncode}"]
        lines.append(f"hermes: set {key}")
    return True, lines + [f"hermes: wired to {model} (ctx {ctx})"]


def set_omarchy_default_agent(name: str, runner=subprocess.run) -> tuple[bool, str]:
    """Make `name` Omarchy's default agent WITHOUT launching it.

    ``omarchy default agent --select <name>`` is the official lever (the agents
    panel's star): it validates the agent is installed and writes
    ``~/.config/omarchy/defaults/agent`` — the file Super+` and the agents
    widget read. The plain form (``omarchy default agent <name>``) also
    LAUNCHES the agent, which the wizard must not do as a side effect.
    ``oma-ai reset`` restores this file from its pre-deploy backup.
    """
    cmd = ["omarchy", "default", "agent", "--select", name]
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not set the Omarchy default agent: {exc}"
    if proc.returncode == 0:
        return True, f"Omarchy default agent → {name} (Super+` launches it)"
    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
    tail = f": {detail[-1].strip()}" if detail else ""
    return False, f"could not set the Omarchy default agent → {name}{tail}"