"""Full-undo safety net for oma-ai-deploy.

The failure mode this exists for: a broken or inadequate AI install leaves a
beginner with a messy system — an "AI setup the agent can never reach" (e.g. a
model that OOMs on a 16 GB card) plus agent configs pointing at a dead
endpoint. An ``omarchy-snapshot`` rollback does NOT clean this up: model files
live outside the root btrfs subvolume and the agent wiring survives, so the OS
rolls back but the mess stays.

``oma-ai reset`` removes everything a deploy installed, no matter what caused
the mess (our script, omarchy's tooling, or the agent misconfiguring itself):

* model files      — ``omarchy-models remove`` / ``lemonade delete``
* agent wiring     — restore the pre-wiring config backups taken by
                     ``oma-ai deploy-record`` (Pi models/settings, Hermes
                     config, Omarchy default-agent file)
* the server       — stop + disable ``lemond.service``
* packages         — only with ``--purge``, via ``omarchy pkg drop``

Design notes:
* State + backups live under ``$XDG_STATE_HOME/oma-ai-deploy`` (never the repo,
  never committed — config backups may contain secrets, so they stay local).
* Reset prefers the recorded state (precise) and falls back to detection
  (``lemonade list --downloaded`` / ``omarchy-models status``) when no state
  exists, so it still works after a lost state file or a manual install.
* Pure helpers (``parse_lemonade_downloaded``) are split out for unit testing;
  command execution takes an injectable runner.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .lemonade import Step, has_lemonade, lemond_active
from .omarchy_models import omarchy_models_available, status_models

STATE_DIR_NAME = "oma-ai-deploy"


# --------------------------------------------------------------------------
# state / backup locations
# --------------------------------------------------------------------------

def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / STATE_DIR_NAME


def _backup_dir() -> Path:
    return state_dir() / "backup"


def _state_file() -> Path:
    return state_dir() / "state.json"


def load_state() -> dict:
    try:
        return json.loads(_state_file().read_text())
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    path = _state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")


def clear_state() -> None:
    try:
        _state_file().unlink()
    except OSError:
        pass


# --------------------------------------------------------------------------
# agent config files the wiring touches (backup targets for reset)
# --------------------------------------------------------------------------

def hermes_config_path() -> Path | None:
    """Resolve the Hermes config file via ``hermes config path``.

    Falls back to the default location. Returns None when Hermes is not
    installed (nothing to back up). Never reads the file contents.
    """
    if shutil.which("hermes") is None:
        return None
    try:
        proc = subprocess.run(
            ["hermes", "config", "path"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    default = Path.home() / ".hermes" / "config.yaml"
    return default if default.exists() else None


def agent_config_paths() -> dict[str, Path]:
    """The config files agent wiring writes to — what reset must restore."""
    paths = {
        "pi_models": Path.home() / ".pi" / "agent" / "models.json",
        "pi_settings": Path.home() / ".pi" / "agent" / "settings.json",
        "default_agent": Path.home() / ".config" / "omarchy" / "defaults" / "agent",
    }
    hermes = hermes_config_path()
    if hermes is not None:
        paths["hermes_config"] = hermes
    return paths


def backup_agent_configs() -> dict[str, dict]:
    """Copy each existing agent config into the state backup dir.

    Returns ``{name: {"existed": bool, "backup": str|None}}`` — recorded in
    state so reset knows whether to restore a file or delete one that the
    wiring created. Idempotent (re-running overwrites the backup).
    """
    bdir = _backup_dir()
    bdir.mkdir(parents=True, exist_ok=True)
    record: dict[str, dict] = {}
    for name, path in agent_config_paths().items():
        if path.exists():
            dest = bdir / f"{name}.bak"
            shutil.copy2(path, dest)
            record[name] = {"existed": True, "backup": str(dest)}
        else:
            record[name] = {"existed": False, "backup": None}
    return record


def restore_agent_configs() -> list[str]:
    """Restore agent configs from backup; delete ones the wiring created.

    Returns human-readable log lines. Safe to run repeatedly.
    """
    backups = load_state().get("config_backups", {})
    paths = agent_config_paths()
    lines: list[str] = []
    for name, info in backups.items():
        path = paths.get(name)
        if path is None:
            continue
        if info.get("existed") and info.get("backup"):
            bak = Path(info["backup"])
            if bak.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(bak, path)
                lines.append(f"restored {name}")
            else:
                lines.append(f"WARNING: backup missing for {name} ({bak}); left as-is")
        elif path.exists():
            path.unlink()
            lines.append(f"removed {name} (did not exist before deploy)")
    return lines


# --------------------------------------------------------------------------
# record what the deploy did
# --------------------------------------------------------------------------

def record_deployment(
    backend: str,
    models: list[str] | None = None,
    recipes: list[str] | None = None,
    agents: list[str] | None = None,
) -> dict:
    """Write the deploy state (backing up agent configs first)."""
    state = {
        "backend": backend,
        "models": list(models or []),
        "recipes": list(recipes or []),
        "agents": list(agents or []),
        "config_backups": backup_agent_configs(),
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_state(state)
    return state


# --------------------------------------------------------------------------
# model removal planning
# --------------------------------------------------------------------------

def parse_lemonade_downloaded(text: str) -> list[str]:
    """Parse ``lemonade list --downloaded`` output into model names. Pure.

    Output is a fixed-width table::

        Model Name            Downloaded   Size (GB)   Details
        -------------------------------------------------------
        Qwen4-35B-A3B-Gufo    Yes          36.80       gufo

    Returns the first column of each data row (skipping header/separator).
    """
    names: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("model name"):
            continue
        if set(stripped) <= {"-"}:
            continue
        # ``lemonade list --downloaded`` prints a status line instead of the
        # table when nothing is downloaded ("No local models downloaded.");
        # parsing it would yield a phantom model literally named "No".
        if stripped.lower().startswith("no local models"):
            continue
        name = stripped.split()[0]
        if name:
            names.append(name)
    return names


def downloaded_lemonade_models() -> list[str]:
    """Models Lemonade has downloaded (best-effort; ``[]`` if unavailable)."""
    if not has_lemonade():
        return []
    try:
        proc = subprocess.run(
            ["lemonade", "list", "--downloaded"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_lemonade_downloaded(proc.stdout)


def omarchy_recipes() -> list[str]:
    """Recipes omarchy-models has set up (via ``omarchy-models status``)."""
    return [m["model_id"] for m in status_models() if m.get("model_id")]


def plan_remove_models(models: list[str], recipes: list[str]) -> list[Step]:
    """Stop+remove omarchy recipes and unload+delete Lemonade models."""
    steps: list[Step] = []
    for recipe in recipes:
        steps.append(
            Step(f"Stop omarchy model '{recipe}'", ["omarchy-models", "stop", recipe])
        )
        steps.append(
            Step(
                f"Remove omarchy model '{recipe}' (weights, manifest, unused image)",
                ["omarchy-models", "remove", recipe],
            )
        )
    for model in models:
        steps.append(Step(f"Unload '{model}' from the Lemonade server", ["lemonade", "unload", model]))
        steps.append(Step(f"Delete Lemonade model '{model}'", ["lemonade", "delete", model]))
    return steps


def plan_stop_service() -> list[Step]:
    if not lemond_active():
        return [Step("Lemonade server service (lemond) is not running - nothing to stop")]
    return [
        Step(
            "Stop + disable the Lemonade server service (lemond.service)",
            # lemond's shutdown unloads a multi-GB model and often exceeds
            # systemd's stop timeout, ending in SIGKILL + a cosmetic "failed
            # (Result: timeout)" state; reset-failed clears it. reset-failed is
            # best-effort - it exits 1 when the unit is not loaded (clean stop),
            # which is harmless. The step's exit code comes from a final
            # is-active check (success iff lemond is no longer running), so
            # neither the stop-timeout nor the reset-failed exit code can produce
            # a false "step failed". Verified on testpc both ways.
            [
                "sudo",
                "sh",
                "-c",
                "systemctl disable --now lemond.service; "
                "systemctl reset-failed lemond.service >/dev/null 2>&1; "
                "! systemctl is-active --quiet lemond.service",
            ],
        )
    ]


def plan_remove_packages(packages: list[str]) -> list[Step]:
    """``omarchy pkg drop`` removes named packages non-interactively."""
    if not packages:
        return []
    return [
        Step(
            f"Remove packages: {', '.join(packages)}",
            ["omarchy", "pkg", "drop", *packages],
        )
    ]


# --------------------------------------------------------------------------
# plan assembly + execution
# --------------------------------------------------------------------------

@dataclass
class ResetPlan:
    model_steps: list[Step] = field(default_factory=list)
    service_steps: list[Step] = field(default_factory=list)
    package_steps: list[Step] = field(default_factory=list)
    restore_configs: bool = True
    summary_models: list[str] = field(default_factory=list)
    summary_recipes: list[str] = field(default_factory=list)

    @property
    def all_steps(self) -> list[Step]:
        return [*self.model_steps, *self.service_steps, *self.package_steps]

    @property
    def is_empty(self) -> bool:
        has_actions = any(step.command is not None for step in self.all_steps)
        return not has_actions and not self._has_config_backups()

    def _has_config_backups(self) -> bool:
        return bool(load_state().get("config_backups"))


def build_reset_plan(
    state: dict | None = None,
    *,
    remove_packages: bool = False,
    packages: list[str] | None = None,
) -> ResetPlan:
    """Assemble the reset plan from recorded state, falling back to detection."""
    state = state if state is not None else load_state()
    models = list(state.get("models") or [])
    recipes = list(state.get("recipes") or [])
    if not models and has_lemonade():
        models = downloaded_lemonade_models()
    elif models and has_lemonade():
        # The recorded list can name models the deploy never actually pulled
        # (wire-agent records both the Pi and the Hermes model so reset can undo
        # either). Only remove what is really on disk: a recorded-but-absent
        # model would otherwise surface as an alarming "step failed" even though
        # the reset succeeded. If detection is unavailable (empty list), keep the
        # recorded list untouched rather than risk leaving models behind.
        downloaded = downloaded_lemonade_models()
        if downloaded:
            present = set(downloaded)
            models = [m for m in models if m in present]
    if not recipes and omarchy_models_available():
        recipes = omarchy_recipes()
    return ResetPlan(
        model_steps=plan_remove_models(models, recipes),
        service_steps=plan_stop_service(),
        package_steps=plan_remove_packages(packages or []) if remove_packages else [],
        restore_configs=True,
        summary_models=models,
        summary_recipes=recipes,
    )


def _default_runner(command: list[str]) -> int:
    return subprocess.run(command, check=False).returncode


def run_reset(
    plan: ResetPlan,
    *,
    assume_yes: bool = False,
    dry_run: bool = False,
    input_fn: Callable[[str], str] = input,
    runner: Callable[[list[str]], int] | None = None,
) -> int:
    """Show the plan, confirm once, execute, restore configs, clear state.

    Returns a process exit code. Failures in individual steps are reported but
    do not abort the rest (a half-removed install is still better than none).
    """
    runner = runner or _default_runner
    steps = plan.all_steps

    print("oma-ai reset - remove everything the AI deploy installed")
    print()
    if plan.summary_recipes:
        print(f"  omarchy models to remove: {', '.join(plan.summary_recipes)}")
    if plan.summary_models:
        print(f"  lemonade models to remove: {', '.join(plan.summary_models)}")
    if plan.restore_configs and load_state().get("config_backups"):
        print("  agent configs to restore: Pi (models/settings), Hermes config, Omarchy default-agent")
    if plan.package_steps:
        print("  packages to remove (see steps below)")
    if plan.is_empty:
        print("  nothing to remove - the system is already clean.")
        print()
        return 0
    print()
    for index, step in enumerate(steps, start=1):
        print(f"  [{index}] {step.description}")
        if step.command is not None:
            print(f"      $ {' '.join(step.command)}")
    print()

    if dry_run:
        print("(dry run - nothing was executed)")
        return 0

    if not assume_yes:
        answer = input_fn("Proceed with removal? [y/N] ").strip().lower()
        if answer != "y":
            print("aborted - nothing was removed")
            return 1

    failures = 0
    for step in steps:
        if step.command is None:
            continue
        print(f"$ {' '.join(step.command)}")
        try:
            returncode = runner(step.command)
        except OSError as exc:
            print(f"  FAILED: {exc}")
            failures += 1
            continue
        if returncode != 0:
            print(f"  (exit {returncode})")
            failures += 1

    if plan.restore_configs:
        for line in restore_agent_configs():
            print(f"  {line}")

    # The deploy state is now stale; drop it so a repeat reset starts clean
    # (detection takes over if anything is still installed).
    clear_state()

    print()
    if failures:
        print(f"reset finished with {failures} step(s) that failed - see above.")
        return 1
    print("reset complete - the AI deploy was removed.")
    return 0