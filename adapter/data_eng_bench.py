"""Native task images, healthchecks, instructions, and test.sh verifier."""

import os
import time
from uuid import uuid4

import worker_storage
import repair_policy
from runner import SOURCE, command, container, require, run_agent

REPO = SOURCE / "data-eng-bench"


def tasks(db):
    if db not in ("duckdb", "snowflake"):
        return []
    return sorted(path.parent.name for path in require(REPO / "tasks").glob("*/task.toml"))


def initialize(name, health):
    if health:
        attempts = max(1, health.get("retries", 1))
        for attempt in range(attempts):
            result = command("docker", "exec", name, "bash", "-c", health["command"],
                             timeout=health.get("timeout_sec", 600), check=False)
            if result.returncode == 0:
                break
            if attempt + 1 == attempts:
                raise RuntimeError(f"Native healthcheck failed: {result.stderr[-2000:]}")
            time.sleep(health.get("interval_sec", 10))
    # ELT's shell tool opens login shells, which wait for this native marker.
    command("docker", "exec", name, "touch", "/tmp/entrypoint_ready")


def resource_limits(environment, db):
    limits = ["--cpus", str(environment.get("cpus", 2)),
              "--memory", f"{environment.get('memory_mb', 8000)}m"]
    if (db == "duckdb" and "storage_mb" in environment
            and os.getenv("ELT_EVAL_ALLOW_UNLIMITED_STORAGE") != "1"):
        limits.extend(["--storage-opt", f"size={environment['storage_mb']}m"])
    return limits


def pause_for_copy(name):
    """Return whether the stopped writer needs to be unpaused after the copy."""
    for attempt in range(1, 4):
        try:
            command("docker", "pause", name, timeout=180)
            return True
        except (RuntimeError, OSError) as error:
            # The daemon can complete a pause even after the CLI fails.
            state = command("docker", "inspect", "--format", "{{.State.Status}}",
                            name, timeout=120).stdout.strip()
            if state in ("paused", "exited"):
                return state == "paused"
            # The OCI freezer has its own deadline, independent of our CLI timer.
            if state != "running" or attempt == 3 or "reached waiting for the cgroup to freeze" not in str(error):
                raise
            worker_storage.lifecycle("pause_retry", container=name, attempt=attempt, state=state)
            time.sleep(2 ** attempt)


def verifier_env(task_id, db):
    """Only price elasticity uses this env override for its standalone DuckDB project."""
    if db == "duckdb" and task_id == repair_policy.PRICE_TASK and repair_policy.enabled():
        return {"DBT_PROJECT_DIR_DUCKDB": repair_policy.PRICE_PROJECT}
    return {}


def save_workspace(name, output):
    """Freeze the isolated job while copying, then publish only a complete directory."""
    target = output / "submission"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    staged = output / (".submission-" + uuid4().hex)
    paused = False
    try:
        paused = pause_for_copy(name)
        command("docker", "cp", f"{name}:/app", staged, timeout=600)
        if not staged.is_dir() or staged.is_symlink():
            raise RuntimeError("Incomplete /app copy")
        staged.rename(target)
        worker_storage.lifecycle("submission_saved", container=name)
    except Exception:
        worker_storage.retain_workspace()
        worker_storage.lifecycle("submission_incomplete", container=name, staging=str(staged))
        raise
    finally:
        if paused:
            try:
                command("docker", "unpause", name, timeout=30)
            except (RuntimeError, OSError):
                worker_storage.lifecycle("unpause_deferred", container=name)


def run(task_id, output, model, db):
    import tomllib

    if task_id not in tasks(db) or db not in ("duckdb", "snowflake"):
        raise ValueError(f"Unsupported data-eng-bench task/backend: {task_id}/{db}")
    task = require(REPO / "tasks" / task_id)
    config = tomllib.loads((task / "task.toml").read_text())
    environment = config["environment"]
    image = f"elt-eval-data-eng-{task_id}"
    command("docker", "build", "-t", image, task / "environment",
            timeout=environment.get("build_timeout_sec", 3000), log=output / "build.log")
    env = {"DB_TYPE": db}
    if db == "snowflake":
        env.update({key: value for key, value in os.environ.items() if key.startswith("SNOWFLAKE_")})
    limits = resource_limits(environment, db)
    snapshot = f"elt-eval-submission:{uuid4().hex}" if db == "snowflake" else None
    scratch = ("/app", "/tmp") if db == "duckdb" and worker_storage.enabled() else ()
    cleanup_done = False
    try:
        with container(image, "/app", env=env, limits=limits, scratch=scratch) as name:
            try:
                initialize(name, environment.get("healthcheck"))
                preserve = bool(scratch and repair_policy.enabled())
                try:
                    agent = run_agent(name, (task / "instruction.md").read_text(), "/app",
                                      output, model, timeout=config["agent"].get("timeout_sec", 4000))
                    if not agent["finished"]:
                        raise RuntimeError(f"Agent failed ({agent.get('exit_status') or 'unknown'}). See agent.json")
                except Exception:
                    if preserve:
                        try:
                            save_workspace(name, output)
                        except Exception as error:
                            worker_storage.lifecycle("partial_snapshot_failed", error=type(error).__name__)
                    raise
                if preserve:
                    save_workspace(name, output)
                else:
                    if not snapshot:
                        command("docker", "stop", "-t", "1", name, timeout=30)
                    command("docker", "cp", f"{name}:/app", output / "submission", timeout=300)
                if snapshot:
                    command("docker", "commit", name, snapshot, timeout=300)
            except BaseException:
                if db == "snowflake":
                    command("docker", "exec", name, "python3", "/cleanup_snowflake.py",
                            check=False, timeout=120)
                    cleanup_done = True
                raise
        with container(snapshot or image, "/app" if snapshot else "/", limits=limits,
                       env=verifier_env(task_id, db), scratch=scratch, empty_app=True) as name:
            try:
                if not snapshot:
                    # Preserve deletions while leaving the image's tools and tests intact.
                    if scratch:
                        # The new volume starts empty. /app itself is a mount point.
                        command("docker", "cp", f"{output / 'submission'}/.", f"{name}:/app/", timeout=300)
                    else:
                        command("docker", "exec", name, "rm", "-rf", "/app", timeout=120)
                        command("docker", "cp", output / "submission", f"{name}:/app", timeout=300)
                    initialize(name, None)
                command("docker", "cp", task / "tests", f"{name}:/tests")
                evaluated = command(
                    "docker", "exec", "-w", "/app", name, "bash", "/tests/test.sh",
                    timeout=config["verifier"].get("timeout_sec", 3000),
                    check=False, log=output / "evaluation.log",
                )
                evaluation = output / "evaluation"
                evaluation.mkdir()
                command("docker", "cp", f"{name}:/logs/verifier/.", evaluation)
                reward = require(evaluation / "reward.txt").read_text().strip()
                if reward not in {"0", "1"}:
                    raise RuntimeError(f"Unexpected native reward: {reward}")
                if reward == "1" and evaluated.returncode:
                    raise RuntimeError("Verifier exited with an error despite reward=1")
                return {"status": "evaluated", "agent_finished": agent["finished"],
                        "storage_limit_enforced": None if scratch else "--storage-opt" in limits,
                        "storage_limit_requested": "--storage-opt" in limits,
                        "native_reward": int(reward), "verifier_exit_code": evaluated.returncode}
            finally:
                if db == "snowflake":
                    command("docker", "exec", name, "python3", "/cleanup_snowflake.py",
                            check=False, timeout=120)
                    cleanup_done = True
    finally:
        # A verifier launch failure must not leave the native Snowflake clone.
        if db == "snowflake" and not cleanup_done:
            command("docker", "run", "--rm", "--entrypoint", "python3", snapshot,
                    "/cleanup_snowflake.py", check=False, timeout=180)
        if snapshot:
            command("docker", "image", "rm", snapshot, check=False, timeout=120)
