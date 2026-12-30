"""Re-run detection: what is deployed, and does the whitelist still agree?

Read-only analysis for the re-run floor (see ``docs/redeploy-spec.md``). When the
installer runs on a machine that already has an AI deploy, ``oma-ai recheck``
reports the recorded setup and whether the *current* whitelist suggests a
different model (drift), so ``smoke.sh`` can offer update / revert / exit instead
of silently re-running the fresh-install flow.

The most important re-run is the repair case ("it's broken"), so this floor is
pure script and never depends on a coding agent — the agent may be the broken
part. The agent-led upgrade (v2) layers on top of the "update" choice later.

``analyze`` is pure (state + report + whitelist in, result out) so the drift
logic is unit-tested without touching hardware; the live checks (is lemond up,
what is on disk) happen in the CLI layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .detect import SystemReport
from .whitelist import ModelSpec, Whitelist, match_gpu


def registered_name(model: ModelSpec) -> str:
    """The Lemonade registered name for a whitelist model.

    Same derivation ``plan_install_model`` uses for ``lemonade load``: the
    explicit ``name`` field when pinned, else ``{repo-basename}-{quant}``.
    """
    return model.name or f"{model.repo.split('/')[-1]}-{model.quant}"


@dataclass
class RecheckResult:
    has_deployment: bool
    backend: str | None = None
    recorded_models: list[str] = field(default_factory=list)
    recorded_agents: list[str] = field(default_factory=list)
    recorded_recipes: list[str] = field(default_factory=list)
    # Whitelist drift (lemonade backend + a GPU match only).
    gpu_matched: bool = False
    gpu_id: str | None = None
    suggested_model_id: str | None = None
    suggested_model_name: str | None = None
    drift: bool = False
    removed_models: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "has_deployment": self.has_deployment,
            "backend": self.backend,
            "recorded_models": self.recorded_models,
            "recorded_agents": self.recorded_agents,
            "recorded_recipes": self.recorded_recipes,
            "gpu_matched": self.gpu_matched,
            "gpu_id": self.gpu_id,
            "suggested_model_id": self.suggested_model_id,
            "suggested_model_name": self.suggested_model_name,
            "drift": self.drift,
            "removed_models": self.removed_models,
        }


def analyze(state: dict, report: SystemReport, whitelist: Whitelist) -> RecheckResult:
    """Compare a recorded deploy state against the current whitelist. Pure."""
    recorded_models = list(state.get("models") or [])
    recorded_agents = list(state.get("agents") or [])
    recorded_recipes = list(state.get("recipes") or [])
    backend = state.get("backend")
    has_deployment = bool(backend or recorded_models or recorded_recipes)

    result = RecheckResult(
        has_deployment=has_deployment,
        backend=backend,
        recorded_models=recorded_models,
        recorded_agents=recorded_agents,
        recorded_recipes=recorded_recipes,
    )
    if not has_deployment:
        return result

    # Whitelist drift only applies to the lemonade backend with a GPU match -
    # omarchy-models picks its own model, there is no whitelist to drift from.
    if backend != "lemonade":
        return result
    match = match_gpu(report, whitelist)
    if match.gpu is None or match.model is None:
        return result

    result.gpu_matched = True
    result.gpu_id = match.gpu.id
    # match_gpu returns the best-fitting model first (the default when it fits).
    suggested = match.model
    result.suggested_model_id = suggested.id
    result.suggested_model_name = registered_name(suggested)
    result.drift = result.suggested_model_name not in recorded_models
    current_names = {registered_name(m) for m in match.gpu.models}
    result.removed_models = [m for m in recorded_models if m not in current_names]
    return result