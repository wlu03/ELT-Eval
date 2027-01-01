"""Task-independent settings and Pilot 2 receipts for the three-way comparison."""

import json
from pathlib import Path

ARMS = {"original": "native", "pilot1": "off", "pilot2": "off"}
ADDED = {"claude", "codex", "deep-agents", "minimax-code", "opencode", "pi"}
NATIVE = {
    "swe": "submit",
    "openhands": "finish",
    "mini-swe": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    "codex-cli": "/tmp/elt-submit",
    "spider": "Terminate",
}


def validate(arm, mode):
    if arm not in ARMS or mode != ARMS[arm]:
        raise ValueError("Comparison arm disagrees with summarization setting")


def configure_bridge(arm, harness, renderer, budget):
    """One isolated gateway per run. Keep the original ELT-Environment checkout read only."""
    from elt_environment import bridge, explicit_finish, pilot_trace

    # Policy only for the HTTP handler. Protocol-level inspect_history() always
    # uses the real detector, so Original keeps the evidence of compaction.
    class ObserveOnly:
        begin = staticmethod(pilot_trace.begin)
        emit = staticmethod(pilot_trace.emit)
        enabled = staticmethod(pilot_trace.enabled)

        @staticmethod
        def summary_marker(messages):
            return None

    class FinishTools:
        ADDED = frozenset(explicit_finish.ADDED | {"codex"})

        @staticmethod
        def prepare(agent, request):
            # ELT-Eval's OpenAI SDK wrapper exposes only shell and apply_patch.
            return explicit_finish.prepare(
                "claude" if agent == "codex" else agent, request
            )

    if set(FinishTools.ADDED) != ADDED or set(explicit_finish.NATIVE) - {
        "codex"
    } != set(NATIVE):
        raise RuntimeError("Review changed submission tools")
    bridge.trace = ObserveOnly if arm == "original" else pilot_trace
    bridge.explicit_finish = FinishTools if arm == "pilot2" else explicit_finish
    return bridge.Bridge(
        renderer,
        max_input_tokens=budget,
        explicit_agent=harness if arm == "pilot2" else None,
    )


class FinishPolicy:
    """Only the gateway has access to this receipt, outside task containers."""

    def __init__(self, harness, directory):
        self.agent = harness
        self.path = Path(directory) / "finish_action.json"
        self.cli = None
        self.action = None

    def record(self, action, turn):
        from elt_environment import pilot_trace as trace

        event = dict(
            agent=self.agent,
            action=action,
            sampled_turn=turn,
            added=self.agent in ADDED,
        )
        trace.emit(
            "trajectory",
            stage="explicit_submission" if event["added"] else "native_action",
            **event,
        )
        self.path.write_text(json.dumps(event) + "\n")

    def inspect(self, message, visible, turn):
        from elt_environment import explicit_finish

        calls = message.get("tool_calls") or []
        agent = self.agent
        kind = explicit_finish.decision(
            "claude" if agent == "codex" else agent, calls, visible
        )
        self.action = kind
        if kind == "submit":
            self.record("submit", turn)
            # Close the SDK transport without dispatching a non-native tool.
            # The original tool call and arguments are already in the trace.
            note = json.loads(calls[0].function.arguments).get("message")
            return {"role": "assistant", "content": note or "Submitted."}
        if kind == "dispatch" and agent in NATIVE:
            names = [tc.function.name for tc in calls]
            if (
                (agent == "spider" and (not calls or "Terminate" in names))
                or NATIVE[agent] in names
                or (
                    agent == "mini-swe"
                    and any(
                        tc.function.name == "bash"
                        and NATIVE[agent] in tc.function.arguments
                        for tc in calls
                    )
                )
            ):
                if (
                    agent != "spider"
                    or calls
                    or "terminate(" in visible.lower().replace(" ", "")
                ):
                    self.record(NATIVE[agent], turn)
        return message

    def confirm_cli(self, pending, turn):
        from elt_environment import explicit_finish

        if self.cli and explicit_finish.cli_confirmed(self.cli, pending):
            self.record(NATIVE[self.agent], turn)
            self.cli = None
            return True
        self.cli = None
        return False


def require_receipt(agent, output, record):
    """A native attempt must have an accepted client exit as well as the sampled action."""
    path = Path(output) / "finish_action.json"
    receipt = json.loads(path.read_text()) if path.is_file() else None
    status = record.get("exit_status")
    valid = (
        receipt
        and receipt["agent"] == agent
        and receipt["action"] == NATIVE.get(agent, "submit")
    )
    if agent in {"swe", "mini-swe", "codex-cli", "spider"}:
        valid = valid and str(status).lower() == "submitted"
    record["finish_action"] = receipt
    if record.get("finished") and not valid:
        record.update(
            finished=False,
            exit_status="unsubmitted_exit",
            error="No confirmed explicit submission",
            client_exit_status=status,
        )
    return record
