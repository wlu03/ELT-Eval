"""Run Spider2-V's native VM tasks with a text accessibility observation."""

import fcntl
import importlib
import json
import math
import os
import re
import shutil
import sys
import time
from contextlib import chdir, contextmanager
from functools import cache
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree

from runner import SOURCE, command, current_agent, current_options, require, run_codex_tools, within, write_json

REPO = SOURCE / "Spider2-V"
DEFAULT_DB = "native"
_STATE = "{uri:deskat:state.at-spi.gnome.org}"
_COMPONENT = "{uri:deskat:component.at-spi.gnome.org}"
_PAIR = re.compile(r"\((-?\d+),\s*(-?\d+)\)")
_OBSERVATION_LIMIT = 12000
SYSTEM = (
    "Complete the task inside the Spider2-V guest desktop. Call desktop_observe to read "
    "the visible text and screen coordinates. Use the guest mouse and keyboard tools to "
    "interact with the applications. Take one action at a time and inspect the updated "
    "desktop when needed. Finish with DONE after completing the task or FAIL if the "
    "requested task is infeasible."
)


@cache
def _roster(repo):
    examples = require(repo / "evaluation_examples")
    manifest = json.loads(require(examples / "test_all.json").read_text())
    roster = {}
    for domain, ids in manifest.items():
        for task_id in ids:
            if task_id in roster:
                raise ValueError(f"Duplicate Spider2-V task ID: {task_id}")
            path = within(examples, f"examples/{domain}/{task_id}/{task_id}.json")
            roster[task_id] = (domain, require(path))
    return roster


def tasks(db):
    return list(_roster(REPO)) if db == DEFAULT_DB else []


def _account_inputs(config):
    """Find the native account settings referenced by this example."""
    if isinstance(config, dict):
        values = config.values()
    elif isinstance(config, list):
        values = config
    else:
        if isinstance(config, str) and config.startswith("evaluation_examples/settings/"):
            yield within(REPO, config)
        return
    for value in values:
        yield from _account_inputs(value)


def _vm_settings():
    executable = shutil.which("vmrun")
    if executable is None:
        raise FileNotFoundError(
            "Spider2-V requires VMware Fusion or Workstation with vmrun on PATH. "
            "See source/Spider2-V/INSTALL_VMWARE.md."
        )
    vmx_path = os.environ.get("SPIDER2_V_VMX")
    if vmx_path:
        vmx = Path(vmx_path).expanduser().resolve()
    else:
        candidates = list((REPO / "vm_data").rglob("*.vmx"))
        if len(candidates) != 1:
            raise FileNotFoundError("Set SPIDER2_V_VMX to the prepared Spider2-V .vmx file.")
        vmx = candidates[0].resolve()
    if vmx.suffix != ".vmx" or not vmx.is_file():
        raise FileNotFoundError(f"Spider2-V VM configuration does not exist: {vmx}")

    target = "fusion" if sys.platform == "darwin" else "ws"
    vmrun = (executable, "-T", target)
    snapshot = os.environ.get("SPIDER2_V_SNAPSHOT", "init_state")
    snapshots = command(*vmrun, "listSnapshots", vmx, timeout=60).stdout.splitlines()
    if snapshot not in {line.strip() for line in snapshots}:
        raise ValueError(f"Spider2-V snapshot {snapshot!r} is absent from {vmx}")
    return vmx, vmrun, snapshot


@contextmanager
def _desktop(output):
    vmx, vmrun, snapshot = _vm_settings()
    sys.path.insert(0, str(REPO))
    try:
        try:
            native = importlib.import_module("desktop_env.envs.desktop_env")
            actions = importlib.import_module("desktop_env.envs.actions")
        except ImportError as exc:
            raise RuntimeError(
                "Install Spider2-V's requirements in the ELT-Eval interpreter used for this run."
            ) from exc
    finally:
        sys.path.remove(str(REPO))

    class VMwareDesktop(native.DesktopEnv):
        # The upstream installer selects Fusion on macOS. Its DesktopEnv uses
        # Workstation arguments for both hosts and retries a failed list forever.
        def _start_emulator(self):
            active = command(*vmrun, "list", timeout=60).stdout.splitlines()
            if self.path_to_vm not in active:
                command(*vmrun, "start", self.path_to_vm, "nogui", timeout=120)

        def _revert_to_snapshot(self, snapshot_name=None):
            command(*vmrun, "revertToSnapshot", self.path_to_vm,
                    snapshot_name or self.snapshot_name, timeout=120)
            time.sleep(5)

        def _get_vm_ip(self):
            return command(*vmrun, "getGuestIPAddress", self.path_to_vm, "-wait",
                           timeout=120).stdout.strip()

        def close(self):
            command(*vmrun, "stop", self.path_to_vm, timeout=60)

    # Reset and scoring share the same VM. Serialize attempts for this fixture.
    with vmx.with_suffix(".elt-eval.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with chdir(REPO):
            env = VMwareDesktop(path_to_vm=str(vmx), snapshot_name=snapshot,
                                action_space="computer_13", cache_dir=str(output / "native-cache"),
                                headless=True, require_a11y_tree=True)
        try:
            yield env, frozenset(actions.KEYBOARD_KEYS)
        finally:
            env.close()


def _accessibility_text(observation, screen):
    tree = observation.get("accessibility_tree")
    if not isinstance(tree, str) or not tree.strip():
        raise RuntimeError("Spider2-V did not return a guest accessibility tree")
    try:
        root = ElementTree.fromstring(tree)
    except ElementTree.ParseError as exc:
        raise RuntimeError("Spider2-V returned an invalid accessibility tree") from exc

    width, height = screen["width"], screen["height"]
    lines = [f"Guest screen {width}x{height}", "role | bounds (x, y, width, height) | name | text"]
    total = sum(map(len, lines))
    for node in root.iter():
        if any(node.get(_STATE + state) != "true" for state in ("showing", "visible")):
            continue
        name = " ".join(node.get("name", "").split())[:240]
        content = " ".join((node.text or "").split())[:360]
        if not (name or content):
            continue
        position = _PAIR.fullmatch(node.get(_COMPONENT + "screencoord", ""))
        size = _PAIR.fullmatch(node.get(_COMPONENT + "size", ""))
        if not position or not size:
            continue
        x, y = map(int, position.groups())
        w, h = map(int, size.groups())
        if w <= 0 or h <= 0 or x >= width or y >= height or x + w <= 0 or y + h <= 0:
            continue
        line = f"{node.tag} | ({x}, {y}, {w}, {h}) | {name} | {content}"
        total += len(line) + 1
        if total > _OBSERVATION_LIMIT:
            lines.append("[Additional accessibility nodes omitted.]")
            break
        lines.append(line)
    if len(lines) == 2:
        lines.append("No named accessibility nodes are visible.")
    return "\n".join(lines)


def _tools(env, observation, keyboard_keys, trajectory, *, sdk_names=False):
    from agents import function_tool

    def bind(function):
        return function if sdk_names else function_tool(function)

    screen = env.vm_screen_size
    if not screen or screen["width"] <= 0 or screen["height"] <= 0:
        raise RuntimeError("Spider2-V did not return the guest screen dimensions")
    state = _accessibility_text(observation, screen)
    done = False

    def step(action):
        nonlocal state, done
        if done:
            return "The guest episode has ended."
        entry = {"action": action}
        trajectory.append(entry)
        try:
            observed, reward, done, info = env.step(action)
            entry.update(reward=reward, done=done, info=info)
            message = info.get("message")
            if isinstance(message, Exception):
                raise RuntimeError("Cannot reach the Spider2-V guest controller") from message
            if not done:
                state = _accessibility_text(observed, screen)
        except Exception as exc:
            entry["infrastructure_error"] = str(exc)
            done = True
            raise
        if done:
            return "The guest episode has ended."
        if info.get("status") == "error":
            return f"Guest action failed: {str(info.get('message', ''))[:500]}\n\n{state}"
        if info.get("returncode", 0) != 0:
            return f"Guest action failed: {str(info.get('error', ''))[:500]}\n\n{state}"
        return state

    @bind
    def desktop_observe() -> str:
        """Read the latest guest accessibility tree with screen coordinates."""
        return state

    @bind
    def desktop_mouse(
        action: Literal["MOVE_TO", "CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "DRAG_TO",
                        "MOUSE_DOWN", "MOUSE_UP"],
        x: int | None = None,
        y: int | None = None,
        button: Literal["left", "right", "middle"] | None = None,
    ) -> str:
        """Move, click or drag in the guest using coordinates from desktop_observe."""
        parameters = {}
        if x is not None or y is not None or action in {"MOVE_TO", "DRAG_TO"}:
            if x is None or y is None or not (0 <= x < screen["width"] and 0 <= y < screen["height"]):
                return "Supply both x and y inside the guest screen."
            if action in {"MOUSE_DOWN", "MOUSE_UP"}:
                return "Move the pointer before pressing or releasing a mouse button."
            parameters.update(x=x, y=y)
        if button is not None:
            if action not in {"CLICK", "MOUSE_DOWN", "MOUSE_UP"}:
                return "This action selects its own mouse button."
            parameters["button"] = button
        return step({"action_type": action, "parameters": parameters})

    @bind
    def desktop_keyboard(action: Literal["PRESS", "HOTKEY", "KEY_DOWN", "KEY_UP"], keys: list[str]) -> str:
        """Press a named key or a combination of guest keyboard keys such as ctrl and a."""
        keys = [key.lower() for key in keys]
        if not keys or any(key not in keyboard_keys or not key.isalnum() for key in keys):
            return "Use named keys or alphanumeric keys. Use desktop_type to enter punctuation."
        if action != "HOTKEY" and len(keys) != 1:
            return "Supply one key for PRESS, KEY_DOWN or KEY_UP."
        parameters = {"keys": keys} if action == "HOTKEY" else {"key": keys[0]}
        return step({"action_type": action, "parameters": parameters})

    @bind
    def desktop_type(text: str) -> str:
        """Type literal text into the focused guest application."""
        return step({"action_type": "TYPING", "parameters": {"text": text}})

    @bind
    def desktop_scroll(clicks: int) -> str:
        """Scroll at the guest pointer, with positive clicks moving up."""
        return step({"action_type": "SCROLL", "parameters": {"clicks": clicks}})

    @bind
    def desktop_status(action: Literal["WAIT", "DONE", "FAIL"]) -> str:
        """Wait for the guest, finish the task, or report an infeasible task."""
        return step(action)

    return [desktop_observe, desktop_mouse, desktop_keyboard, desktop_type, desktop_scroll, desktop_status]


def run(task_id, output, model, db):
    if db != DEFAULT_DB or task_id not in _roster(REPO):
        raise ValueError(f"Unsupported Spider2-V task/backend: {task_id}/{db}")
    kind = current_agent()
    if kind == "swe":
        raise ValueError("Spider2-V's guest desktop tools require codex, claude, or openhands")
    domain, path = _roster(REPO)[task_id]
    task = json.loads(path.read_text())
    if task.get("id") != task_id:
        raise ValueError(f"Spider2-V task ID does not match its published roster: {path}")
    for settings in sorted(set(_account_inputs(task))):
        if not settings.is_file():
            raise FileNotFoundError(f"Missing native Spider2-V account settings: {settings}")

    output = Path(output).resolve()
    trajectory = []
    with _desktop(output) as (env, keys):
        with chdir(REPO):
            observation = env.reset(task_config=task)
        try:
            tools = _tools(env, observation, keys, trajectory, sdk_names=kind != "codex")
            if kind == "codex":
                agent = run_codex_tools(task["instruction"], SYSTEM, output, model, tools, timeout=1800)
            else:
                from sdk_backend import run_sdk_tools

                agent = run_sdk_tools(kind, task["instruction"], SYSTEM, output, model, tools,
                                      options=current_options(), timeout=1800)
        finally:
            write_json(output / "desktop_actions.json", trajectory)
        if trajectory and "infrastructure_error" in trajectory[-1]:
            raise RuntimeError(trajectory[-1]["infrastructure_error"])
        with chdir(REPO):
            score = float(env.evaluate())
    if not math.isfinite(score):
        raise ValueError(f"Spider2-V's native evaluator returned a non-finite score: {score}")
    native = {"domain": domain, "task_id": task_id, "score": score,
              "action_space": "computer_13", "observation_space": "a11y_tree"}
    write_json(output / "native.json", native)
    return {"status": "evaluated", "agent_finished": agent["finished"], "native_result": native}
