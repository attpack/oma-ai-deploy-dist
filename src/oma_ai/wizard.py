"""oma-ai wizard — Textual guided first-run setup (Phase 4, task 13).

Chains the installer end to end — detect -> server -> model -> install ->
verify -> configure — so a new Omarchy user never has to type a command.

UX rules (standing, PROJECT.md + Adrian):
- PATIENT INPUT, ALWAYS. Never time out waiting for the user: people re-read
  questions and mull over answers (Hermes-times-out finding, 2027-01-01).
  Every gate waits as long as it takes — no timers, no auto-advance. The only
  bounded waits in this file are shutdown-safety polls that never rush the
  user (see ``_gate_wait``).
- Pause-for-key at information gates; nothing scrolls past a first-time reader.
- Borders + emoji + line prefixes separate process output (heavy border,
  ``  | `` lines) from interactive prompts (accent-bordered action bar).
- Agent wiring is done by the wizard itself — it writes each detected agent's
  config directly (the Omarchy menu route was proven broken in testing).
- Snapshot reminder + gate before every system-modifying step.
- Safe-by-default: the recommended model is starred, the memory-fit guard caps
  context windows, and a refusal-to-fit is shown, not hidden.
"""

from __future__ import annotations

import subprocess
import threading

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Footer, Header, RichLog, Static
from textual.worker import get_current_worker

from .agents import (
    AgentStatus,
    detect_agents,
    hermes_base_url,
    pi_base_url,
    set_omarchy_default_agent,
    wire_hermes,
    wire_pi,
)
from .detect import SystemReport, detect_system
from .lemonade import (
    DEFAULT_SERVER_URL,
    Step,
    lemonade_gate_error,
    plan_install_model,
    plan_install_server,
    verify_server,
)
from .reset import record_deployment
from .whitelist import GpuSpec, MatchResult, ModelSpec, load_whitelist, match_gpu

# The agent-friendly context window we request; the memory-fit guard caps it
# to whatever this machine can actually hold (finding #5 protection).
WIZARD_REQUESTED_CTX = 65536
# Conservative KV dtype, matching the CLI default.
WIZARD_KV_DTYPE = "fp16"

_BARS = (
    "bar-welcome",
    "bar-detect",
    "bar-nomatch",
    "bar-server",
    "bar-model",
    "bar-install",
    "bar-verify",
    "bar-verify-fail",
    "bar-configure",
    "bar-done",
    "bar-gate",
)


class WizardApp(App):
    """Guided local-AI setup for new Omarchy users."""

    TITLE = "oma-ai wizard"

    CSS = """
    #status {
        height: 3;
        content-align: left middle;
        border: round $accent;
        padding: 0 1;
    }
    #output {
        height: 1fr;
        border: heavy $secondary;
        padding: 0 1;
    }
    #actions {
        height: auto;
        min-height: 3;
        border: round $success;
        padding: 0 1;
    }
    .bar {
        height: auto;
        width: 100%;
    }
    .bar Button {
        margin: 0 1 0 0;
    }
    #gate-prompt {
        height: auto;
        padding: 0 0 1 0;
    }
    .model-group-head {
        height: auto;
        padding: 1 0 0 0;
        text-style: bold;
        color: $accent;
    }
    .model-card {
        height: auto;
        width: 100%;
    }
    .model-card Button {
        width: 100%;
        margin: 0 0 1 0;
    }
    .model-stock Button {
        border: round $success;
    }
    .model-uncensored Button {
        border: round $accent;
    }
    .model-note {
        height: auto;
        padding: 0 0 0 2;
    }
    .model-gate {
        height: auto;
        padding: 0 0 0 2;
        color: $warning;
    }
    #bar-model.hide-uncensored .model-uncensored {
        display: none;
    }
    """

    BINDINGS = [Binding("ctrl+q", "quit", "Quit", priority=True)]

    def __init__(self) -> None:
        super().__init__()
        self._report: SystemReport | None = None
        self._detect_error: str = ""
        self._match: MatchResult | None = None
        self._gpu: GpuSpec | None = None
        self._models: list[ModelSpec] = []
        self._server_steps: list[Step] = []
        self._install_steps: list[Step] = []
        self._chosen: ModelSpec | None = None
        self._plan_after: str = ""
        self._gate: dict | None = None
        # One snapshot gate per plan batch (testpc notes #3/#4); the pair is
        # reset at the start of every batch in _start_plan.
        self._snapshot_gate_shown: bool = False
        self._snapshot_confirmed: bool = False
        # Detection is fast (sysfs reads) and needed to build the model bar,
        # so run it once up front. Any failure degrades to a message, not a
        # crash — the wizard must survive weird hardware.
        try:
            self._report = detect_system()
            self._match = match_gpu(self._report, load_whitelist())
            if self._match.gpu is not None:
                self._gpu = self._match.gpu
                self._models = list(self._gpu.models)
        except Exception as exc:  # noqa: BLE001 - detection must never kill the UI
            self._detect_error = f"{exc.__class__.__name__}: {exc}"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("🧭 oma-ai wizard — guided local AI setup", id="status")
        yield RichLog(id="output", markup=False, wrap=True, highlight=False)
        with Vertical(id="actions"):
            with Horizontal(id="bar-welcome", classes="bar"):
                yield Button("▶ Begin", id="begin", variant="success")
            with Horizontal(id="bar-detect", classes="bar"):
                yield Button("Continue ▶", id="detect-continue", variant="success")
                yield Button("🔄 Re-check agents", id="agents-recheck")
                yield Button("Exit", id="exit-detect")
            with Horizontal(id="bar-nomatch", classes="bar"):
                yield Button("Exit", id="exit-nomatch", variant="error")
            with Horizontal(id="bar-server", classes="bar"):
                yield Button("▶ Run server setup", id="server-proceed", variant="success")
                yield Button("Exit", id="exit-server")
            with Vertical(id="bar-model", classes="bar hide-uncensored"):
                yield Static(
                    "Standard models — curated & benchmarked for your GPU:",
                    classes="model-group-head",
                )
                for model in self._models:
                    if model.uncensored:
                        continue
                    yield from self._model_card(model, uncensored=False)
                if any(m.uncensored for m in self._models):
                    yield Static(
                        "Uncensored variants — fewer refusals, same base model:",
                        classes="model-group-head model-uncensored",
                    )
                    for model in self._models:
                        if not model.uncensored:
                            continue
                        yield from self._model_card(model, uncensored=True)
                    with Horizontal(classes="model-toggle-row"):
                        yield Button(
                            "👁 Show uncensored models", id="toggle-uncensored"
                        )
            with Horizontal(id="bar-install", classes="bar"):
                yield Button("▶ Download + load", id="install-proceed", variant="success")
                yield Button("Change selected model", id="model-back", variant="primary")
                yield Button("Exit", id="exit-install")
            with Horizontal(id="bar-verify", classes="bar"):
                yield Button("Continue ▶", id="verify-continue", variant="success")
                yield Button("Retry check", id="verify-retry")
            with Horizontal(id="bar-verify-fail", classes="bar"):
                yield Button("Retry check", id="verify-retry-fail")
                yield Button("Exit", id="exit-verify-fail")
            with Horizontal(id="bar-configure", classes="bar"):
                yield Button("Finish ✔", id="configure-done", variant="success")
            with Horizontal(id="bar-done", classes="bar"):
                yield Button("Exit", id="exit-done", variant="primary")
            with Vertical(id="bar-gate", classes="bar"):
                yield Static("", id="gate-prompt")
                with Horizontal():
                    yield Button("", id="gate-1", variant="success")
                    yield Button("", id="gate-2")
                    yield Button("", id="gate-3", variant="error")

    def on_mount(self) -> None:
        self._show_bar("bar-welcome")
        self._set_status("Welcome")
        self._log("🧭 oma-ai wizard — guided local AI setup")
        self._log("")
        self._log("This wizard will:")
        self._log("  1. detect your hardware")
        self._log("  2. install the Lemonade Server model runtime")
        self._log("  3. download a curated, benchmarked model that fits your GPU")
        self._log("  4. verify real inference")
        self._log("  5. wire your coding agent (Pi / Hermes) to the local model")
        self._log("")
        self._log("Nothing happens until you press Begin. You can exit anytime (Ctrl+Q).")

    # ------------------------------------------------------------------ UI

    def _log(self, text: str = "") -> None:
        self.query_one("#output", RichLog).write(text)

    def _set_status(self, text: str) -> None:
        self.query_one("#status", Static).update(f"🧭  {text}")

    def _show_bar(self, bar_id: str | None) -> None:
        for name in _BARS:
            self.query_one(f"#{name}").display = name == bar_id

    def _log_plan(self, steps: list[Step]) -> None:
        for index, step in enumerate(steps, 1):
            self._log(f"  [{index}/{len(steps)}] {step.description}")
            if step.command is not None:
                self._log("      $ " + " ".join(step.command))
            if step.snapshot_required:
                self._log("      ! system-modifying step — you'll be asked to confirm")

    def _log_agents(self) -> None:
        """Show which coding agents are installed + why you'd use each.

        Surfaces the Hermes install hint and is re-checkable from the action
        bar, so a user who installs Hermes mid-wizard never has to restart
        (testpc note #1).
        """
        status = detect_agents()
        self._log("")
        self._log("🤖 Coding agents on this machine:")
        self._log(f"    Pi      : {'✅ installed' if status.pi_installed else '— not found'}")
        self._log(f"    Hermes  : {'✅ installed' if status.hermes_installed else '— not found'}")
        self._log("")
        self._log("    Which to use:")
        self._log("      Pi     — a coding agent for the terminal; quick, private,")
        self._log("               offline help while you work.")
        self._log("      Hermes — a full local assistant for bigger tasks that need")
        self._log("               more room and context.")
        if status.pi_installed and status.hermes_installed:
            self._log("      You have both — reach for Pi on quick terminal coding,")
            self._log("      Hermes when a task needs more context.")
        if not status.hermes_installed:
            self._log("")
            self._log("    Want Hermes?  Super+Space → type 'hermes' → select install.")
            self._log("    Then press 'Re-check agents' below — no need to quit.")
        if not status.any_installed:
            self._log("")
            self._log("    No agent yet? Pi ships with Omarchy. Hermes installs via")
            self._log("    Super+Space → 'hermes'. The wizard wires whichever it finds.")

    # -------------------------------------------------------------- dispatch

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if self._gate is not None and bid in ("gate-1", "gate-2", "gate-3"):
            self._resolve_gate(bid)
            return
        if bid == "begin":
            self._start_detect()
        elif bid == "detect-continue":
            self._show_server_plan()
        elif bid == "agents-recheck":
            self._log("")
            self._log("🔄 Re-checking agents…")
            self._log_agents()
        elif bid.startswith("exit"):
            self.exit()
        elif bid == "model-back":
            self._show_model_pick()
        elif bid == "toggle-uncensored":
            self._toggle_uncensored()
        elif bid.startswith("model-"):
            self._pick_model(bid.removeprefix("model-"))
        elif bid == "server-proceed":
            self._start_plan(self._server_steps, after="model")
        elif bid == "install-proceed":
            self._start_plan(self._install_steps, after="verify")
        elif bid == "verify-continue":
            self._show_configure()
        elif bid in ("verify-retry", "verify-retry-fail"):
            self._start_verify()
        elif bid == "configure-done":
            self._show_done()

    # --------------------------------------------------------------- phases

    def _start_detect(self) -> None:
        self._set_status("Phase 1/5 · 🔍 Detect hardware")
        self._log("")
        self._log("🔍 Detecting hardware…")
        if self._detect_error:
            self._log(f"  ❌ detection failed: {self._detect_error}")
            self._show_bar("bar-nomatch")
            return
        report = self._report
        if report is None:  # pragma: no cover - guarded by _detect_error above
            self._show_bar("bar-nomatch")
            return
        self._log(f"  OS   : {report.os_pretty or report.os_id or 'unknown'}")
        if report.ram_bytes:
            self._log(f"  RAM  : {report.ram_bytes / 1024**3:.1f} GiB")
        else:
            self._log("  RAM  : unknown")
        for gpu in report.gpus:
            vram = f"{gpu.vram_bytes / 1024**3:.1f} GiB VRAM" if gpu.vram_bytes else "VRAM unknown"
            self._log(f"  GPU  : {gpu.name or 'unknown'} ({gpu.slot}, {vram})")
        match = self._match
        if match is None or match.gpu is None:
            self._log("")
            self._log("  ❌ No whitelisted GPU match — v1 of this wizard supports the RX 9070 XT.")
            if match is not None:
                for reason in match.reasons:
                    self._log(f"     - {reason}")
            self._log("  GPU support PRs are welcome (see the README).")
            self._show_bar("bar-nomatch")
            return
        self._log("")
        self._log(f"  ✅ Whitelist match: {match.gpu.name}")
        if not self._models:
            self._log("  ❌ This GPU matched but no whitelisted model fits this machine.")
            self._show_bar("bar-nomatch")
            return
        if match.model is not None:
            self._log(f"  ★ Recommended model: {match.model.id} ({match.model.quant})")
        self._log_agents()
        self._show_bar("bar-detect")

    def _show_server_plan(self) -> None:
        if self._gpu is None:  # pragma: no cover - unreachable after the nomatch stop
            self._show_bar("bar-nomatch")
            return
        self._set_status("Phase 2/5 · 🖥️  Lemonade Server")
        # Developer NOTE: steps are repo-internal reminders; the end user gets
        # the guard notes (which do not carry that prefix) but not those.
        self._server_steps = [
            step
            for step in plan_install_server(self._gpu)
            if not step.description.startswith("NOTE:")
        ]
        self._log("")
        self._log("🖥️  Plan — Lemonade Server (the local model runtime):")
        self._log_plan(self._server_steps)
        self._log("")
        self._log("Review the plan, then choose Run. Every system-modifying step")
        self._log("pauses and asks first — and nothing ever times out on you.")
        self._show_bar("bar-server")

    def _model_card(self, model: ModelSpec, uncensored: bool):
        """Yield one selectable model card: button + its notes + gate badge.

        Notes live inside the card (next to the selectable button) instead of
        in a separate log region — the split made users cross-reference two
        areas (testpc note #6). Colour + grouping come from the card classes.
        """
        star = "★ " if model.default else "   "
        size = (
            f"{model.min_vram_bytes / 1024**3:.1f} GiB" if model.min_vram_bytes else ""
        )
        grp = "model-uncensored" if uncensored else "model-stock"
        with Vertical(classes=f"model-card {grp}"):
            yield Button(
                f"{star}{model.id}  ({model.quant} · {size})",
                id=f"model-{model.id}",
            )
            if model.notes:
                yield Static(f"    {model.notes}", classes="model-note")
            yield Static("", id=f"gate-{model.id}", classes="model-gate")

    def _show_model_pick(self) -> None:
        self._set_status("Phase 3/5 · 🧠 Choose model")
        n_stock = sum(1 for m in self._models if not m.uncensored)
        n_uncensored = sum(1 for m in self._models if m.uncensored)
        self._log("")
        self._log(
            f"🧠 Choose a model — showing all {len(self._models)} curated for your GPU "
            f"({n_stock} standard, {n_uncensored} uncensored)."
        )
        self._log("   Nothing is downloaded until you pick one.")
        # Gate badges depend on the installed Lemonade version, which is only
        # known now (the server-install step may have just changed it) — so
        # paint them here, never baked into compose().
        for model in self._models:
            gate_error = lemonade_gate_error(model)
            try:
                self.query_one(f"#gate-{model.id}", Static).update(
                    f"    ⚠ {gate_error}" if gate_error else ""
                )
            except Exception:  # noqa: BLE001 - a missing badge must not break the screen
                pass
        self._log("")
        self._log(
            "Press the model you want. ★ = recommended safe default. "
            "⚠ = needs a newer Lemonade Server."
        )
        if n_uncensored:
            self._log(
                "Uncensored models are hidden by default — use the toggle to see them."
            )
        self._show_bar("bar-model")

    def _toggle_uncensored(self) -> None:
        bar = self.query_one("#bar-model")
        bar.toggle_class("hide-uncensored")
        hidden = bar.has_class("hide-uncensored")
        self.query_one("#toggle-uncensored", Button).label = (
            "👁 Show uncensored models" if hidden else "🙈 Hide uncensored models"
        )

    def _pick_model(self, model_id: str) -> None:
        model = next((m for m in self._models if m.id == model_id), None)
        if model is None:
            return
        gate_error = lemonade_gate_error(model)
        if gate_error:
            # Refuse rather than plan a pull that cannot load: the installed
            # Lemonade's llama.cpp rejects this model's architecture.
            self._log("")
            self._log(f"⚠ Cannot install {model.id} yet:")
            self._log(f"  {gate_error}")
            self._log("  Pick another model, or update Lemonade Server and re-run.")
            return
        self._chosen = model
        self._set_status("Phase 4/5 · 📦 Install model")
        self._install_steps = [
            step
            for step in plan_install_model(
                self._gpu,
                model,
                report=self._report,
                ctx=WIZARD_REQUESTED_CTX,
                kv_dtype=WIZARD_KV_DTYPE,
            )
            if not step.description.startswith("NOTE:")
        ]
        self._log("")
        self._log(f"📦 Plan — download + load {model.id}:")
        self._log_plan(self._install_steps)
        self._log("")
        self._log("The download can take a while depending on your connection.")
        self._show_bar("bar-install")

    def _start_verify(self) -> None:
        self._set_status("Phase 5/5 · ✅ Verify inference")
        self._log("")
        self._log("✅ Health-checking the local server (this can take a few seconds)…")
        self._show_bar(None)
        self._verify_worker()

    def _show_configure(self) -> None:
        self._set_status("Finishing · 🔌 Wire your agent")
        self._log("")
        self._log("🔌 Wiring your coding agent(s) to the local model…")
        self._show_bar(None)
        self._wire_worker()

    def _record_before_wiring(self, model_name: str, status: AgentStatus) -> None:
        """Snapshot agent configs + deploy state BEFORE touching any config.

        ``oma-ai reset`` restores agent configs from these backups — the finish
        screen promises "Undo anything, anytime" — so recording AFTER wiring
        would back up the already-wired state and make undo a no-op.
        Best-effort: a recording failure warns but never blocks the wiring.
        """
        agents = [
            name
            for name, installed in (
                ("pi", status.pi_installed),
                ("hermes", status.hermes_installed),
            )
            if installed
        ]
        try:
            record_deployment(
                backend=self._gpu.default_backend if self._gpu else "unknown",
                models=[model_name],
                agents=agents,
            )
        except OSError:
            self.call_from_thread(
                self._log,
                "  ⚠ could not record deploy state — 'oma-ai reset' may not "
                "fully undo the wiring",
            )

    @work(thread=True, exclusive=True)
    def _wire_worker(self) -> None:
        """Wire the detected agent(s) to the local model.

        Runs off the UI thread because hermes wiring shells out to
        ``hermes config set`` once per setting.
        """
        model_name = self._chosen.name if self._chosen else ""
        if not model_name:
            self.call_from_thread(self._log, "  ❌ No model selected — nothing to wire.")
            self.call_from_thread(self._show_bar, "bar-configure")
            return
        status = detect_agents()
        wired: list[str] = []
        if not status.any_installed:
            self.call_from_thread(
                self._log,
                "  No coding agent detected on this machine.\n"
                "  Install Pi or Hermes, then re-run this wizard to wire it.",
            )
        if status.any_installed:
            self._record_before_wiring(model_name, status)
        if status.pi_installed:
            try:
                for line in wire_pi(model_name, pi_base_url(DEFAULT_SERVER_URL)):
                    self.call_from_thread(self._log, f"  {line}")
            except OSError as exc:
                self.call_from_thread(self._log, f"  ❌ pi: could not write config: {exc}")
            else:
                wired.append("pi")
        if status.hermes_installed:
            ok, lines = wire_hermes(model_name, hermes_base_url(DEFAULT_SERVER_URL))
            for line in lines:
                self.call_from_thread(self._log, f"  {line}")
            if ok:
                wired.append("hermes")
        # Hook the wired agent into Omarchy's Super+` / agents widget: with a
        # single agent, make it the default (no launch). With two, leave the
        # chooser — which agent Super+` opens is a user preference.
        default_set = ""
        if len(wired) == 1:
            d_ok, d_line = set_omarchy_default_agent(wired[0])
            self.call_from_thread(self._log, f"  {d_line}")
            if d_ok:
                default_set = wired[0]
        elif len(wired) > 1:
            self.call_from_thread(
                self._log,
                "  Two agents wired — Super+` shows the agent chooser.\n"
                "  Pick a default there (the star), or run:\n"
                "      omarchy default agent --select <name>",
            )
        self.call_from_thread(self._configure_done, wired, default_set)

    def _configure_done(self, wired: list[str], default_set: str = "") -> None:
        self._log("")
        self._log("  ▶ Launch your agent:")
        if "pi" in wired:
            self._log("      Pi     — type  pi  in a terminal")
        if "hermes" in wired:
            self._log("      Hermes — Super+Space → type 'hermes' → Enter")
        if not wired:
            self._log("      (no agent wired — install Pi or Hermes, then re-run)")
        if default_set:
            self._log(f"  Super+` now launches {default_set} directly.")
        self._log("")
        self._log("  Undo anything, anytime:  oma-ai reset")
        self._show_bar("bar-configure")

    def _show_done(self) -> None:
        self._set_status("Done · 🎉 All set")
        model_line = self._chosen.id if self._chosen else "your model"
        self._log("")
        self._log("🎉 All set!")
        self._log("  - Lemonade Server is installed and running")
        self._log(f"  - Model: {model_line} (see the plan above for load details)")
        self._log("  - Verify anytime:   oma-ai verify")
        self._log("  - Undo everything:  oma-ai reset")
        self._log("")
        self._log("Happy local AI!")
        self._show_bar("bar-done")

    # ------------------------------------------------------------ execution

    def _start_plan(self, steps: list[Step], after: str) -> None:
        self._plan_after = after
        # Fresh snapshot gate for this batch (notes #3/#4).
        self._snapshot_gate_shown = False
        self._snapshot_confirmed = False
        self._show_bar(None)
        if not steps:
            self._plan_complete()
            return
        self._execute_plan(steps)

    @work(thread=True, exclusive=True)
    def _execute_plan(self, steps: list[Step]) -> None:
        total = len(steps)
        for index, step in enumerate(steps, 1):
            self.call_from_thread(self._log, f"  [{index}/{total}] {step.description}")
            if step.command is None:
                continue
            self.call_from_thread(self._log, "      $ " + " ".join(step.command))
            if step.snapshot_required:
                if not self._snapshot_gate_shown:
                    # Ask once per batch; the answer covers every
                    # system-modifying step that follows (notes #3/#4).
                    self._snapshot_gate_shown = True
                    self.call_from_thread(
                        self._log, "      ! system-modifying step — snapshot recommended"
                    )
                    if self._gate_wait("snapshot", step) != "proceed":
                        self.call_from_thread(self._log, "      skipped by user")
                        continue
                    self._snapshot_confirmed = True
                elif not self._snapshot_confirmed:
                    self.call_from_thread(
                        self._log, "      skipped (snapshot not confirmed for this batch)"
                    )
                    continue
            if step.command and step.command[0] == "sudo" and not self._sudo_ok():
                # sudo cannot prompt safely inside the TUI (raw-mode terminal):
                # hand the user the exact command for a terminal instead.
                self.call_from_thread(self._log, "      🔑 needs administrator rights")
                if self._gate_wait("sudo", step) != "proceed":
                    self.call_from_thread(self._log, "      skipped by user")
                    continue
                self.call_from_thread(
                    self._log, "      (marked done — you ran it in a terminal)"
                )
                continue
            rc = self._run_command(step.command)
            if rc != 0 and not step.allow_failure:
                decision = self._gate_wait("failure", step, rc)
                while decision == "retry":
                    rc = self._run_command(step.command)
                    if rc == 0:
                        break
                    decision = self._gate_wait("failure", step, rc)
                if decision == "exit":
                    self.call_from_thread(self._exit_wizard)
                    return
                if rc != 0:
                    self.call_from_thread(self._log, "      skipped by user")
                    continue
            elif rc != 0:
                self.call_from_thread(
                    self._log, f"      (exit {rc} — allowed for this step)"
                )
        self.call_from_thread(self._plan_complete)

    def _run_command(self, command: list[str]) -> int:
        worker = get_current_worker()
        self.call_from_thread(self._log, "      ┌ command output")
        try:
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,  # an interactive prompt can never hang us
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self.call_from_thread(self._log, f"      └ FAILED to start: {exc}")
            return 127
        if proc.stdout is not None:
            for line in proc.stdout:
                if worker.is_cancelled:
                    proc.terminate()
                    break
                self.call_from_thread(self._log, "      | " + line.rstrip())
        rc = proc.wait()
        self.call_from_thread(self._log, f"      └ exit {rc}")
        return rc

    @staticmethod
    def _sudo_ok() -> bool:
        try:
            proc = subprocess.run(
                ["sudo", "-n", "true"], capture_output=True, timeout=10, check=False
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def _plan_complete(self) -> None:
        self._log("")
        self._log("  ✅ Plan finished.")
        if self._plan_after == "model":
            self._show_model_pick()
        elif self._plan_after == "verify":
            self._start_verify()

    # ----------------------------------------------------------------- gates

    def _gate_wait(self, kind: str, step: Step, rc: int = 0) -> str:
        """Pause the worker until the user decides.

        Blocks the worker thread only — the UI stays fully responsive — and
        there is deliberately NO user-facing timeout: the poll below exists
        only so an exiting/cancelled app can release the worker. Users are
        never rushed (Hermes-times-out finding, 2027-01-01).
        """
        worker = get_current_worker()
        event = threading.Event()
        self._gate = {"event": event, "decision": None, "kind": kind}
        self.call_from_thread(self._show_gate, kind, step, rc)
        while True:
            if event.wait(timeout=0.25):
                break
            if worker.is_cancelled:
                break
        gate = self._gate
        self._gate = None
        if gate is None:
            return "skip"
        return gate.get("decision") or "skip"

    def _show_gate(self, kind: str, step: Step, rc: int) -> None:
        prompt = self.query_one("#gate-prompt", Static)
        button1 = self.query_one("#gate-1", Button)
        button2 = self.query_one("#gate-2", Button)
        button3 = self.query_one("#gate-3", Button)
        if kind == "snapshot":
            prompt.update(
                "⚠️  This step changes your system — pausing to ask first.\n"
                f"    Step: {step.description}\n"
                "\n"
                "    A snapshot is a restore point: it saves your system so you\n"
                "    can undo these changes if anything goes wrong. Strongly\n"
                "    recommended before continuing.\n"
                "\n"
                "    Take one: via the Omarchy menu, or run\n"
                "        omarchy-snapshot\n"
                "    in a terminal.\n"
                "\n"
                "    Have you taken a snapshot?"
            )
            button1.label = "Yes — proceed"
            button2.label = "Skip this step"
            button3.display = False
        elif kind == "sudo":
            prompt.update(
                "🔑  This step needs administrator rights, which the wizard\n"
                "    cannot request safely from inside the TUI.\n"
                "    Open a terminal and run:\n"
                f"    $ {' '.join(step.command or [])}\n"
                "    Then choose Continue."
            )
            button1.label = "I ran it — continue"
            button2.label = "Skip this step"
            button3.display = False
        else:  # failure
            prompt.update(
                f"❌  Step failed (exit {rc}):\n"
                f"    {step.description}\n"
                "    You can retry, skip it, or exit."
            )
            button1.label = "Retry"
            button2.label = "Skip this step"
            button3.label = "Exit"
            button3.display = True
        self._show_bar("bar-gate")
        button1.focus()

    def _resolve_gate(self, bid: str) -> None:
        gate = self._gate
        if gate is None:
            return
        index = int(bid.removeprefix("gate-"))
        gate["decision"] = self._gate_decision(index, gate["kind"])
        gate["event"].set()
        self._show_bar(None)

    @staticmethod
    def _gate_decision(index: int, kind: str) -> str:
        if kind == "failure":
            return {1: "retry", 2: "skip", 3: "exit"}[index]
        return {1: "proceed", 2: "skip"}[index]

    # --------------------------------------------------------------- verify

    @work(thread=True, exclusive=True)
    def _verify_worker(self) -> None:
        ok, message = verify_server(DEFAULT_SERVER_URL)
        self.call_from_thread(self._verify_done, ok, message)

    def _verify_done(self, ok: bool, message: str) -> None:
        self._log(f"  {message}")
        self._log("")
        if ok:
            self._log("The server is live. Continue to wire your agent.")
            self._show_bar("bar-verify")
        else:
            self._log("  The server may still be loading the model — give it a")
            self._log("  minute, then Retry. Nothing times out here: the wizard")
            self._log("  waits for you, not the other way round.")
            self._show_bar("bar-verify-fail")

    def _exit_wizard(self) -> None:
        self.exit()


def run_wizard() -> int:
    """Entry point used by ``oma-ai wizard``. Returns a process exit code."""
    WizardApp().run()
    return 0