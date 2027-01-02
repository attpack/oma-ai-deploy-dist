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
- Menu-first: the configure step points at Omarchy's own menus/levers.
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

from .detect import SystemReport, detect_system
from .lemonade import (
    DEFAULT_SERVER_URL,
    Step,
    lemonade_gate_error,
    plan_install_model,
    plan_install_server,
    verify_server,
)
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
                yield Button("Exit", id="exit-detect")
            with Horizontal(id="bar-nomatch", classes="bar"):
                yield Button("Exit", id="exit-nomatch", variant="error")
            with Horizontal(id="bar-server", classes="bar"):
                yield Button("▶ Run server setup", id="server-proceed", variant="success")
                yield Button("Exit", id="exit-server")
            with Vertical(id="bar-model", classes="bar"):
                for model in self._models:
                    star = "★ " if model.default else "   "
                    yield Button(f"{star}{model.id}  ({model.quant})", id=f"model-{model.id}")
            with Horizontal(id="bar-install", classes="bar"):
                yield Button("▶ Download + load", id="install-proceed", variant="success")
                yield Button("Choose another model", id="model-back", variant="primary")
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
        self._log("  5. point you at Omarchy's menus to wire your agent")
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
        elif bid.startswith("exit"):
            self.exit()
        elif bid == "model-back":
            self._show_model_pick()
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
        self._log(
            f"  ✅ Whitelist match: {match.gpu.name} ({match.gpu.id}), "
            f"backend {match.gpu.default_backend}"
        )
        if not self._models:
            self._log("  ❌ This GPU matched but no whitelisted model fits this machine.")
            self._show_bar("bar-nomatch")
            return
        if match.model is not None:
            self._log(f"  ★ Recommended model: {match.model.id} ({match.model.quant})")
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

    def _show_model_pick(self) -> None:
        self._set_status("Phase 3/5 · 🧠 Choose model")
        self._log("")
        self._log("🧠 Choose a model (curated + benchmarked for your GPU):")
        for model in self._models:
            star = "★" if model.default else " "
            size = (
                f"{model.min_vram_bytes / 1024**3:.1f} GiB VRAM min"
                if model.min_vram_bytes
                else ""
            )
            gate_error = lemonade_gate_error(model)
            mark = " ⚠" if gate_error else ""
            self._log(f"  {star} {model.id}  ({model.quant}, {size}){mark}")
            if model.notes:
                self._log(f"      {model.notes}")
            if gate_error:
                self._log(f"      ⚠ {gate_error}")
        self._log("")
        self._log("Press the model you want. ★ = the recommended safe default.")
        self._show_bar("bar-model")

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
        self._log("🔌 Wire your agent — menu-first (use Omarchy's own controls):")
        self._log("")
        self._log("  Hermes:")
        self._log("    1. Omarchy menu → AI → Hermes")
        self._log("    2. In Hermes, open Local Models and pick your model —")
        self._log("       it is served locally by Lemonade Server.")
        self._log("")
        self._log("  Pi: ships with Omarchy; point it at the local server if asked.")
        self._log("")
        self._log("  Prefer automation? scripts/wire-agent.sh (in this repo)")
        self._log("  wires Pi/Hermes non-interactively.")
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
                self.call_from_thread(
                    self._log, "      ! system-modifying step — snapshot recommended"
                )
                if self._gate_wait("snapshot", step) != "proceed":
                    self.call_from_thread(self._log, "      skipped by user")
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
                "⚠️  System-modifying step:\n"
                f"    {step.description}\n"
                "    Have you taken an omarchy-snapshot checkpoint?\n"
                "    (Omarchy menu, or `omarchy-snapshot` in a terminal)"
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