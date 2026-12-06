"""DEC Bench's native scenario containers and five-gate verifier."""

import fcntl
import hashlib
import json
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from runner import SOURCE, command, container, require, run_agent, write_json

REPO = SOURCE / "dec-bench"
DEFAULT_DB = "native"
PERSONAS = ("baseline", "informed")
GATES = {"functional", "correct", "robust", "performant", "production"}
WORKDIR = "/workspace"
PROMPT_NOTE = (
    "Start long-lived services in the background with logs redirected. "
    "Verify the service is reachable before continuing. "
    "Your work is scored by the benchmark's automated assertions."
)
_COMPONENT = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_LEGACY_REDPANDA_INSTALLER = re.compile(r"https://dl\.redpanda\.com/[^/]+/redpanda/cfg/setup/bash\.deb\.sh")
_REDPANDA_INSTALLER = "https://linux.pkg.redpanda.com/setup-redpanda.deb.sh"


def _prompt_path(repo, scenario, harness, persona):
    return repo / "scenarios" / scenario / "harnesses" / harness / "prompts" / f"{persona}.md"


def tasks(db):
    if db != DEFAULT_DB:
        return []
    task_ids = []
    for config in sorted(require(REPO / "scenarios").glob("*/scenario.json")):
        scenario = config.parent.name
        spec = json.loads(config.read_text())
        if spec["id"] != scenario or not _COMPONENT.fullmatch(scenario):
            raise ValueError(f"Invalid DEC Bench scenario ID: {spec['id']}")
        for harness in spec["harnesses"]:
            if not _COMPONENT.fullmatch(harness):
                raise ValueError(f"Invalid DEC Bench harness ID: {harness}")
            config_path = require(REPO / "apps/web/data/harnesses" / f"{harness}.json")
            harness_spec = json.loads(config_path.read_text())
            # Hosted variants bind credentials or the Docker socket into the solver.
            if harness_spec.get("runtime", {}).get("binds"):
                continue
            for persona in PERSONAS:
                if _prompt_path(REPO, scenario, harness, persona).is_file():
                    task_ids.append(f"{scenario}@{harness}@{persona}")
    return sorted(task_ids)


@contextmanager
def _frozen_sources(revision):
    # Native Docker layers write a generated harness script into their build context.
    # A private checkout keeps that write and the grading inputs revision-matched.
    with tempfile.TemporaryDirectory(prefix="elt-eval-dec-source-") as temp:
        snapshot = Path(temp) / "source"
        command("git", "worktree", "add", "--detach", snapshot, revision, cwd=REPO, timeout=180)
        try:
            yield snapshot
        finally:
            command("git", "worktree", "remove", "--force", snapshot,
                    cwd=REPO, check=False, timeout=60)


def _native_image(repo, scenario, harness, version, output):
    image = f"{scenario}.{harness}.codex.elt-eval.{version}"
    common_dir = command("git", "rev-parse", "--path-format=absolute", "--git-common-dir",
                         cwd=REPO, timeout=30).stdout.strip()
    # Upstream build.sh uses shared intermediate image tags irrespective of revision.
    with (Path(common_dir) / "elt-eval-dec-build.lock").open("w") as build_lock:
        fcntl.flock(build_lock.fileno(), fcntl.LOCK_EX)
        if command("docker", "image", "inspect", image, check=False, timeout=30).returncode:
            # Redpanda retired the repository baked into older DEC checkouts.
            # Update only the installer URL in the disposable build context.
            dockerfile = require(repo / "docker/base/Dockerfile")
            original = dockerfile.read_text()
            updated = _LEGACY_REDPANDA_INSTALLER.sub(_REDPANDA_INSTALLER, original)
            if updated != original:
                dockerfile.write_text(updated)
            command(
                "bash", "docker/build.sh", "--scenario", scenario, "--harness", harness,
                "--agent", "codex", "--model", "elt-eval", "--version", version,
                "--base-image", f"elt-eval-dec-bench-base:{version}", cwd=repo,
                timeout=3600, log=output / "build.log",
            )
    return image


def _prepare(name, state, output):
    # The mounted stub stops the upstream script at the model boundary. Services,
    # readiness probes and scenario and harness seeds still run through its script.
    command("docker", "exec", name, "/opt/dec-bench/run-agent.sh",
            log=output / "setup.log", timeout=600)
    command("docker", "exec", name, "test", "!", "-e", "/scenario/assertions", timeout=30)
    command("docker", "exec", name, "test", "!", "-e", "/opt/dec-bench/eval-core/src", timeout=30)
    # The native agent inherits these runtime exports after setup. Our shared
    # shell enters through docker exec and needs the same environment.
    profile = state / "elt-eval-dec-bench.sh"
    profile.write_text(
        'if [ -n "${BASH_VERSION:-}" ]; then\n'
        '    . /opt/dec-bench/lib.sh\n'
        '    source_scenario_env >/dev/null\n'
        '    detect_services\n'
        'fi\n'
    )
    command("docker", "cp", profile, f"{name}:/etc/profile.d/{profile.name}", timeout=30)


def _write_native_session(state, agent, meta, wall_clock):
    finished = bool(agent["finished"])
    usage = agent.get("usage") or {}
    input_details = usage.get("input_tokens_details") or {}
    (state / ".agent-exit-code").write_text(f"{int(not finished)}\n")
    (state / ".wall-clock-seconds").write_text(f"{int(wall_clock)}\n")
    (state / "session.log").write_text("".join(
        json.dumps(item, default=str) + "\n" for item in (agent.get("trajectory") or [])
    ))
    write_json(state / "agent-metrics.json", {
        "agentSteps": agent.get("num_turns", 0),
        "tokensUsed": usage.get("total_tokens", 0),
        "inputTokens": usage.get("input_tokens", 0),
        "outputTokens": usage.get("output_tokens", 0),
        "cachedInputTokens": input_details.get("cached_tokens", 0),
    })
    write_json(state / "run-meta.json", meta)


def _evaluate(name, repo, scenario, harness, model, state, output):
    command("docker", "cp", f"{state}/.", f"{name}:/output/", timeout=120)
    for source, target in (
        (repo / "scenarios" / scenario / "assertions", "/scenario/assertions"),
        (repo / "packages/eval-core/src", "/opt/dec-bench/eval-core/src"),
    ):
        command("docker", "exec", name, "mkdir", "-p", target, timeout=30)
        command("docker", "cp", f"{require(source)}/.", f"{name}:{target}/", timeout=120)
    evaluation = command("docker", "exec", "-e", f"MODEL={model}", name,
                         "/opt/dec-bench/run-evaluator.sh",
                         timeout=600, log=output / "evaluation.log", check=False)
    native_json = output / "native.json"
    copied = command("docker", "cp", f"{name}:/output/result.json", native_json,
                     timeout=60, check=False)
    if copied.returncode:
        raise RuntimeError(f"DEC Bench produced no native grade. See {output / 'evaluation.log'}")
    try:
        result = json.loads(native_json.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"DEC Bench produced invalid grade JSON: {native_json}") from exc
    if (not isinstance(result, dict) or set(result.get("gates", {})) != GATES
            or not isinstance(result.get("normalized_score"), (int, float))
            or not 0 <= result["normalized_score"] <= 1
            or result.get("scenario") != scenario or result.get("harness") != harness):
        raise RuntimeError(f"DEC Bench produced an incomplete native grade: {native_json}")
    command("docker", "cp", f"{name}:/output/assertion-log.json", output / "assertion-log.json",
            timeout=60)
    return result, evaluation.returncode


def run(task_id, output, model, db):
    if task_id not in tasks(db):
        raise ValueError(f"Unsupported DEC Bench task/backend: {task_id}/{db}")
    scenario, harness, persona = task_id.split("@")
    revision = command("git", "rev-parse", "HEAD", cwd=REPO, timeout=30).stdout.strip()
    version = f"git-{revision[:12]}"

    with _frozen_sources(revision) as repo, tempfile.TemporaryDirectory(
        prefix="elt-eval-dec-state-", dir=output,
    ) as temp:
        state = Path(temp)
        prompt_file = require(_prompt_path(repo, scenario, harness, persona))
        prompt_bytes = prompt_file.read_bytes()
        prompt = prompt_bytes.decode("utf-8")
        # Both inputs are required before the agent starts, even on cached images.
        require(repo / "scenarios" / scenario / "assertions")
        require(repo / "packages/eval-core/src")
        prompt_meta = {
            "persona": persona,
            "planMode": "no-plan",
            "promptPath": f"/scenario/{prompt_file.relative_to(repo / 'scenarios' / scenario)}",
            "promptSha256": hashlib.sha256(prompt_bytes).hexdigest(),
            "promptContent": prompt,
            "promptPreview": prompt[:1000],
        }
        image = _native_image(repo, scenario, harness, version, output)
        stub = state / "agent-stub.sh"
        stub.write_text("#!/bin/sh\nexit 0\n")
        stub.chmod(0o755)
        env = {
            "PERSONA": persona,
            "PLAN_MODE": "no-plan",
            "EVAL_SCENARIO": scenario,
            "EVAL_HARNESS": harness,
            "EVAL_VERSION": version,
            "EVAL_AGENT": "elt-bench",
            "MODEL": model or "default",
        }
        with container(image, "/",
                       mounts=[(stub, "/opt/dec-bench/agent/run.sh", True)], env=env) as name:
            _prepare(name, state, output)
            start = time.monotonic()
            agent = run_agent(name, prompt, WORKDIR, output, model, extra_instructions=PROMPT_NOTE)
            _write_native_session(state, agent, prompt_meta, time.monotonic() - start)
            command("docker", "cp", f"{name}:{WORKDIR}", output / "submission", timeout=300)
            result, exit_code = _evaluate(
                name, repo, scenario, harness, agent.get("model") or env["MODEL"], state, output,
            )
    return {
        "status": "evaluated",
        "agent_finished": bool(agent["finished"]),
        "native_result": result,
        "verifier_exit_code": exit_code,
        "upstream_revision": revision,
        "scenario": scenario,
        "harness": harness,
        "persona": persona,
        "prompt_sha256": prompt_meta["promptSha256"],
    }
