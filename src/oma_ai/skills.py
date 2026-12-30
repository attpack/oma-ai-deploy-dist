"""Bundle the project's agent skills into the user's coding agent.

The deploy leaves skills in each wired agent's skill directory so the agent can
benchmark the local model and share a working setup back to the project (the
``oma-ai-share`` skill). Install copies from the repo's ``skills/`` directory;
``oma-ai reset`` removes them again (full-undo principle).

Pure filesystem operations — no subprocess, no secrets. ``source`` and ``home``
are injectable so unit tests never touch the real agent directories.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# Repo root = the directory containing src/ (this file is src/oma_ai/skills.py).
# When installed via curl|bash the checkout lives at ~/oma-ai-deploy, so this
# resolves to <checkout>/skills there too.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SKILLS_SOURCE = REPO_ROOT / "skills"


def agent_skill_dir(agent: str, home: Path | None = None) -> Path | None:
    """Where an agent discovers skills; ``None`` for an unknown agent."""
    base = Path(home) if home is not None else Path.home()
    if agent == "pi":
        return base / ".pi" / "agent" / "skills"
    if agent == "hermes":
        return base / ".hermes" / "skills"
    return None


def bundled_skills(source: Path | None = None) -> list[str]:
    """Skill names shipped in the repo (directories holding a SKILL.md)."""
    src = Path(source) if source is not None else SKILLS_SOURCE
    if not src.is_dir():
        return []
    return sorted(
        d.name for d in src.iterdir() if d.is_dir() and (d / "SKILL.md").is_file()
    )


def install_skills(
    agents: list[str], *, source: Path | None = None, home: Path | None = None
) -> list[str]:
    """Copy every bundled skill into each agent's skill dir. Returns log lines.

    Replaces any previous copy, so re-running a deploy refreshes the skill.
    Unknown agents are reported, not fatal.
    """
    src = Path(source) if source is not None else SKILLS_SOURCE
    names = bundled_skills(src)
    lines: list[str] = []
    for agent in agents:
        target_root = agent_skill_dir(agent, home)
        if target_root is None:
            lines.append(f"WARNING: unknown agent '{agent}' - skipped skill install")
            continue
        for name in names:
            dst = target_root / name
            target_root.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src / name, dst)
            lines.append(f"installed skill '{name}' for {agent}")
    return lines


def remove_skills(
    agents: list[str], *, source: Path | None = None, home: Path | None = None
) -> list[str]:
    """Remove the bundled skills from each agent's skill dir. Returns log lines.

    Only removes skills this project ships (matched by name from ``source``); a
    user's own skills with other names are untouched. Idempotent - safe to
    re-run, and a no-op when nothing was installed.
    """
    names = bundled_skills(source)
    lines: list[str] = []
    for agent in agents:
        target_root = agent_skill_dir(agent, home)
        if target_root is None:
            continue
        for name in names:
            dst = target_root / name
            if dst.is_dir():
                shutil.rmtree(dst)
                lines.append(f"removed skill '{name}' from {agent}")
    return lines


def skill_status(
    agents: list[str] | None = None,
    *,
    source: Path | None = None,
    home: Path | None = None,
) -> dict:
    """``{agent: {skill_name: installed_bool}}`` for the bundled skills."""
    names = bundled_skills(source)
    status: dict = {}
    for agent in agents or ["pi", "hermes"]:
        root = agent_skill_dir(agent, home)
        status[agent] = {
            name: bool(root is not None and (root / name / "SKILL.md").is_file())
            for name in names
        }
    return status