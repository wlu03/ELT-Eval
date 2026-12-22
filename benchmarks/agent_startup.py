"""Open Spider's public AirBnB project through each real adapter without sampling a model."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shlex
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ENV = Path(os.environ.get("ELT_ENVIRONMENT_ROOT", ROOT.parent / "ELT-Environment"))
sys.path[:0] = [str(ROOT), str(ROOT / "agents")]

TOOLS = {
    "codex": "shell",
    "swe": "bash",
    "claude": "mcp__elt__container_bash",
    "openhands": "container_bash",
}
READ = """import duckdb, pathlib, yaml
assert pathlib.Path.cwd() == pathlib.Path('/workspace')
project = yaml.safe_load(open('dbt_project.yml'))
profile = yaml.safe_load(open('profiles.yml'))[project['profile']]
database = profile['outputs'][profile['target']]['path']
with duckdb.connect(database, read_only=True) as db:
    assert db.execute('select count(*) from information_schema.tables').fetchone()[0] > 0
print('spider-ready')
"""


def worker():
    import tinker_backend

    config = json.load(sys.stdin)

    @asynccontextmanager
    async def endpoint(*args, **kwargs):
        yield config["endpoint"]

    # Install the local transport before importing the backends that bind it.
    tinker_backend.model_endpoint = endpoint
    import runner
    import swe_tools
    from adapter import spider2_dbt

    agent = config["agent"]
    output = Path(config["output"])
    if agent == "swe":
        path = Path(config["archive"]) if config["archive"] else swe_tools.cache_path()
        wheels = path.read_bytes()
        if hashlib.sha256(wheels).hexdigest() != swe_tools.LINT_ARCHIVE_SHA256:
            raise ValueError("expected the verified offline editor archive")
        swe_tools._lint_wheels = lambda: wheels
    with runner.agent_options(runner.AgentOptions(agent, 5, 2048)):
        records = spider2_dbt.records(spider2_dbt.BENCH / "examples/spider2-dbt.jsonl")
        task = next(item for item in records if item["instance_id"] == "airbnb001")
        prompt = spider2_dbt.native_prompt(task)
        project = spider2_dbt.BENCH / "examples" / task["instance_id"]
        workspace = runner.copy_workspace(project, output / "workspace")
        # A Linux checkout can be owner-only. The cap-dropped fixture container
        # has a different UID. Expose only these public files in its private copy.
        workspace.chmod(0o755)
        for name in ("dbt_project.yml", "profiles.yml", "airbnb.duckdb"):
            (workspace / name).chmod(0o644)
        with runner.container(
            runner.RUNTIME_IMAGE,
            "/workspace",
            [(workspace, "/workspace", False)],
            {"DBT_PROFILES_DIR": "/workspace"},
            limits=("--network=none", "--pull=never", "--cap-drop=ALL", "--memory=1g", "--cpus=2"),
        ) as name:
            record = runner.run_agent(
                name,
                prompt,
                "/workspace",
                output,
                model="inkling-mini",
                timeout=120,
                extra_instructions=spider2_dbt.tool_instructions(),
            )
        if not record["finished"] or (output / "prompt.txt").read_text() != prompt:
            raise AssertionError("incomplete session or changed prompt")


class FixtureRenderer:
    def create_conversation_prefix_with_tools(self, tools, text):
        return [{"role": "system", "content": text}]

    def build_generation_prompt(self, messages):
        return SimpleNamespace(length=512)


async def test_agent(agent, args, folder):
    from elt_environment.bridge import Bridge
    from elt_environment.protocol import call, completion, text_content

    bridge = Bridge(FixtureRenderer())
    python = ROOT / (".venv-openhands" if agent == "openhands" else ".venv") / "bin/python"
    values = {
        name: os.environ[name]
        for name in (
            "PATH",
            "TMPDIR",
            "LANG",
            "DOCKER_HOST",
            "DOCKER_CONTEXT",
            "DOCKER_CONFIG",
            "ELT_EVAL_SWE_PYTHON",
            "HOME",
        )
        if name in os.environ
    }
    values.update(
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        ELT_ENVIRONMENT_ROOT=str(ENV.resolve()),
    )
    await bridge.start()
    proc = pending = done = None
    expected = TOOLS[agent]
    startup = None
    observed = False
    calls = 0
    try:
        config = {
            "agent": agent,
            "output": str(folder),
            "archive": str(args.archive.resolve()) if args.archive else None,
            "endpoint": {
                "url": f"http://127.0.0.1:{bridge.port}/v1",
                "token": bridge.token,
                "model": "fixture",
                "usage_log": str(folder / "unused"),
            },
        }
        proc = await asyncio.create_subprocess_exec(
            python,
            str(Path(__file__).resolve()),
            "--worker",
            cwd=ROOT,
            env=values,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=None if args.verbose else asyncio.subprocess.DEVNULL,
        )
        done = asyncio.create_task(proc.communicate(json.dumps(config).encode()))
        while True:
            pending = asyncio.create_task(bridge.pending.get())
            finished, _ = await asyncio.wait(
                [pending, done, bridge.failure], timeout=150, return_when=asyncio.FIRST_COMPLETED
            )
            if bridge.failure in finished:
                raise AssertionError(bridge.failure.result())
            if done in finished:
                await done
                if proc.returncode or startup is None or not observed:
                    raise AssertionError(
                        f"{agent} failed the native startup check, use --verbose for worker logs"
                    )
                return {**startup, "calls": calls, "tool": expected}
            if pending not in finished or calls > 7:
                raise TimeoutError(agent)
            item = pending.result()
            request = item.request
            calls += 1
            names = {tool["name"] for tool in request.tools}
            reply = {"role": "assistant", "content": "airbnb.duckdb"}
            if startup is None:
                rendered = json.dumps([request.messages, request.tools], default=str)
                if any(
                    value in rendered for value in (bridge.token, "answer_key/", "/gold/airbnb001")
                ):
                    raise AssertionError("private runtime data in startup messages or tools")
            if startup is None and expected in names:
                text = "\n".join(text_content(m.get("content")) for m in request.messages)
                prompt = (folder / "prompt.txt").read_text()
                system = (folder / "system_prompt.txt").read_text()
                if text.count(prompt) != 1 or text.count(system) != 1:
                    raise AssertionError("changed, missing or repeated client instructions")
                if f"Use {expected} for Bash" not in system:
                    raise AssertionError("missing or contradictory startup instructions")
                if "Verify your work" not in system or "read applicable AGENTS.md" not in system:
                    raise AssertionError("incomplete common task instructions")
                command = "python -c " + shlex.quote(READ)
                key = {"codex": "commands", "swe": "command"}.get(agent, "command_text")
                arguments = {key: [command] if agent == "codex" else command}
                reply.update(content="", tool_calls=[call(expected, arguments, "read-check")])
                startup = {
                    "protocol": request.protocol,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
                    "system_bytes": len(system.encode()),
                }
            elif startup is not None and not observed:
                output = "\n".join(
                    text_content(m.get("content")) for m in request.messages if m["role"] == "tool"
                )
                if "spider-ready" not in output:
                    raise AssertionError(f"{agent} missed the database observation")
                observed = True
                if agent == "swe":
                    reply.update(content="", tool_calls=[call("submit", {}, "submit-check")])
                elif agent == "openhands" and "finish" in names:
                    reply.update(
                        content="",
                        tool_calls=[call("finish", {"message": "airbnb.duckdb"}, "finish-check")],
                    )
            elif startup is None and names:
                raise AssertionError(f"{agent} expected {expected}, got {sorted(names)}")
            item.reply.set_result(completion(request, reply, 512, 20))
    finally:
        if pending and not pending.done():
            pending.cancel()
        await bridge.close()
        if proc and proc.returncode is None:
            try:
                await asyncio.wait_for(asyncio.shield(done), 15)
            except TimeoutError:
                proc.kill()
                await proc.wait()


async def main(args):
    sys.path.insert(0, str(ENV / "src"))
    results = {}
    for agent in args.agent or TOOLS:
        with tempfile.TemporaryDirectory(prefix="eval-start-") as tmp:
            results[agent] = await test_agent(agent, args, Path(tmp))
        print(agent, "passed", file=sys.stderr, flush=True)
    if len({record["prompt_sha256"] for record in results.values()}) != 1:
        raise AssertionError("different native Spider prompts")
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        if any(reference.get(name) != result for name, result in results.items()):
            raise AssertionError("native prompt, system instructions, protocol, tool or call count changed")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=list(TOOLS), action="append")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--verbose", action="store_true", help="Show private worker logs")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        asyncio.run(main(args))
