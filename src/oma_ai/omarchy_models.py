"""omarchy-models backend: recipe setup + active-model discovery.

Omarchy ships ``omarchy-models``, a recipe-based local model system. Each
recipe runs in a container runtime and exposes an OpenAI-compatible endpoint
(default ``http://127.0.0.1:11435/v1``). This module lets oma-ai-deploy offer
it as a backend that needs no AI/VRAM knowledge from the user:
``omarchy-models use best text`` picks the best-fitting model automatically.

Unlike the Lemonade path (curated whitelist + explicit pull/load), here the
model choice and VRAM fitting are delegated to omarchy-models itself.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

from .lemonade import Step  # reuse the Step dataclass + run_plan machinery

# omarchy's wrapper scripts read OMARCHY_PATH. It is exported in a desktop
# session but NOT in a non-login shell (ssh, cron, curl|bash), where commands
# like `omarchy update` die on an unbound variable. Default it so headless
# runs work; an existing value always wins.
_DEFAULT_OMARCHY_PATH = "/usr/share/omarchy"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OMARCHY_PATH", _DEFAULT_OMARCHY_PATH)
    return env


def omarchy_models_available() -> bool:
    return shutil.which("omarchy-models") is not None


# A status entry looks like:
#   inkling-2-mini-llamacpp (Inkling 2 Mini) on llamacpp-inkling2: inactive
#     endpoint http://127.0.0.1:11435/v1 · model id inkling-2-mini-llamacpp · context 65536
_HEADER_RE = re.compile(
    r"^(?P<model_id>\S+)\s+\((?P<name>.+?)\)\s+on\s+(?P<runtime>\S+):\s+(?P<state>\S+)\s*$"
)
# Lenient about the separator between fields (currently a middle dot).
_DETAIL_RE = re.compile(
    r"endpoint\s+(?P<endpoint>\S+).*?model id\s+(?P<detail_id>\S+).*?context\s+(?P<context>\d+)"
)


def parse_status(text: str) -> list[dict]:
    """Parse ``omarchy-models status`` output into a list of model dicts.

    Pure function — testable against recorded output. Returns ``[]`` for the
    "No local model has been set up" case (and any unparseable input).
    """
    models: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        header = _HEADER_RE.match(line)
        if header:
            current = {
                "model_id": header.group("model_id"),
                "name": header.group("name"),
                "runtime": header.group("runtime"),
                "state": header.group("state"),
                "active": header.group("state") == "active",
                "endpoint": None,
                "context": None,
            }
            models.append(current)
            continue
        detail = _DETAIL_RE.search(line)
        if detail and current is not None:
            current["endpoint"] = detail.group("endpoint")
            current["context"] = int(detail.group("context"))
            if detail.group("detail_id"):
                current["model_id"] = detail.group("detail_id")
    return models


def pick_active(models: list[dict]) -> dict | None:
    """The active model, else the first set-up model, else None. Pure."""
    for model in models:
        if model["active"]:
            return model
    return models[0] if models else None


def status_models() -> list[dict]:
    """Run ``omarchy-models status`` and parse it. ``[]`` if unavailable."""
    if not omarchy_models_available():
        return []
    try:
        proc = subprocess.run(
            ["omarchy-models", "status"],
            capture_output=True,
            text=True,
            timeout=60,
            env=_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_status(proc.stdout)


def active_model() -> dict | None:
    """The active omarchy model, else the first set-up one, else None."""
    return pick_active(status_models())


def plan_use_recipe(recipe: str | None = None) -> list[Step]:
    """Plan ``omarchy-models use ...``. ``recipe=None`` -> best text model.

    ``use`` downloads weights, sets up the container runtime and starts the
    model — omarchy-models checks VRAM/RAM fit and picks for you, so the user
    never has to reason about model size or memory.
    """
    if recipe:
        command = ["omarchy-models", "use", recipe]
        description = f"Set up and run the '{recipe}' model via omarchy-models"
    else:
        command = ["omarchy-models", "use", "best", "text"]
        description = (
            "Let omarchy-models pick and run the best text model for this "
            "machine (it checks VRAM/RAM fit for you)"
        )
    return [
        Step(description, command, snapshot_required=True),
        Step(
            "omarchy-models handles model selection + memory fitting — when it "
            "finishes, the model is served at an OpenAI-compatible endpoint "
            "(see `oma-ai omarchy-model` for the exact URL)"
        ),
    ]