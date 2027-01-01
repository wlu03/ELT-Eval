"""Offline fixture. Use a temporary empty workspace, a local deterministic provider and no model."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from elt_environment.bridge import Bridge
from elt_environment.env import cached_renderer
from elt_environment.protocol import call, completion

from external_harness import CLIENTS, communicate, run_spider
from summary_history import History, Ledger
from tinker_backend import INKLING_MINI


def sdk(cfg, endpoint, temp):
    cfg.update(endpoint=endpoint, output=str(temp))
    worker = os.getenv("ELT_EVAL_PYTHON", str(Path.home() / "elt-venv/bin/python"))
    p = subprocess.run(
        [worker, "-B", str(Path(__file__).with_name("fixture_sdk.py"))],
        input=json.dumps(cfg),
        text=True,
        capture_output=True,
        timeout=180,
    )
    if p.returncode:
        print(p.stderr[-920:].replace(endpoint["token"], "[redacted]"))
        raise RuntimeError("SDK fixture failed")
    return json.loads(p.stdout.strip().splitlines()[-1])


async def one(h, b, temp):
    from comparison_policy import ADDED, FinishPolicy, require_receipt
    policy = FinishPolicy(h, temp) if os.getenv("ELT_COMPARE_ARM") == "pilot2" else None
    name = subprocess.check_output(
        [
            "docker",
            "run",
            "--pull=never",
            "-d",
            "--rm",
            "--network",
            "none",
            "--tmpfs",
            "/tmp:rw,exec,size=3g",
            "--tmpfs",
            "/workspace:rw,exec,size=64m",
            "--entrypoint",
            "sleep",
            "elt-eval-duckdb:latest",
            "720",
        ],
        text=True,
    ).strip()
    try:
        cfg = dict(
            agent=h,
            container=name,
            prompt="Offline interaction test. Return DONE.",
            cwd="/workspace",
            timeout=300,
            max_tokens=10240,
            max_turns=300,
            context_length=65536,
        )
        endpoint = dict(url=f"http://127.0.0.1:{b.port}/v1", token=b.token)
        job = asyncio.create_task(
            asyncio.to_thread(
                run_spider if h == "spider" else communicate if h in CLIENTS else sdk,
                cfg,
                endpoint,
                temp,
            )
        )
        count = 0
        while not job.done():
            try:
                p = await asyncio.wait_for(b.pending.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            count += 1
            msg = {"role": "assistant", "content": "DONE"}
            if h == "spider":
                msg["content"] = 'Action: Terminate(output="DONE")'
            if h == "swe":
                msg.update(content="DONE", tool_calls=[call("submit", {}, "call_3")])
            if h == "openhands":
                msg.update(content="", tool_calls=[call("finish", {"message": "DONE"}, "call_4")])
            if h == "mini-swe":
                msg.update(
                    content="Submit the empty fixture.",
                    tool_calls=[
                        call("bash", {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}, "call_1")
                    ],
                )
            if h == "codex-cli" and count == 1:
                msg.update(
                    content="", tool_calls=[call("exec_command", {"cmd": "/tmp/elt-submit"}, "call_2")]
                )
            if policy:
                if h == "codex-cli" and count > 1:
                    assert policy.confirm_cli(p, count - 1)
                else:
                    if h in ADDED:
                        assert "submit" in {tool["name"] for tool in p.request.tools}
                        msg.update(content="", tool_calls=[call("submit", {"message": "DONE"}, "end")])
                    msg = policy.inspect(msg, msg["content"], count)
            if not p.reply.done():
                reply = completion(p.request, msg, p.observation.length, 12)
                if policy and policy.action == "cli_submit":
                    policy.cli = reply
                p.reply.set_result(reply)
        result = await job
        if policy:
            require_receipt(h, temp, result)
        print(
            h, "requests", count, "finished", result["finished"], result.get("exit_status"), flush=True
        )
        assert result["finished"] and count
    finally:
        subprocess.run(["docker", "stop", "--time", "1", name], capture_output=True, timeout=120)


async def test_summary(renderer, temp):
    from elt_environment.protocol import Request

    calls = []

    async def compact(prompt, turn):
        calls.append(prompt.length)
        assert prompt.length <= 55296
        return "Result of task step was 42."

    h = History(renderer, 55296, compact, Ledger(temp / "fixture.jsonl", "secret-key"))
    req = Request(
        "chat",
        {},
        [
            dict(role="system", content="Keep the task"),
            dict(role="user", content="Find solution."),
            dict(
                role="assistant", content="", tool_calls=[call("bash", {"command": "echo test"}, "c1")]
            ),
            dict(role="tool", tool_call_id="c1", content="data sample " * 40000),
            dict(role="assistant", content="Continue"),
            dict(role="user", content="Check the result"),
        ],
        [],
        set(),
    )
    before = req.render(renderer)
    if os.environ.get("ELT_EVAL_SUMMARY") == "off":
        from elt_environment import pilot_trace as trace
        os.environ["ELT_PILOT_TRACE"] = str(temp)
        try:
            after = req.render(renderer, max_input_tokens=55296)
            assert not calls and before.length > 55296 >= after.length
            rec = json.loads((temp / "context_metrics.jsonl").read_text())
            assert (rec["before"], rec["after"]) == (before.length, after.length)
            assert trace.summary_marker([dict(role="system",content="You are a conversation summarizer")])
            assert "data sample " * 40000 == req.messages[3]["content"]
            print("oversize test: in", before.length, "out", after.length, "summaries",len(calls),flush=True)
        finally:
            os.environ.pop("ELT_PILOT_TRACE",None)
        return
    after = await h.prepare(req, before, 1)
    assert calls and before.length > 55296 and after.length < 55296
    count = len(calls)
    assert (await h.prepare(req, before, 2)).length == after.length and len(calls) == count
    print(
        "summary synthetic input",
        before.length,
        "output",
        after.length,
        "summary chunks",
        count,
        flush=True,
    )


async def main():
    renderer = cached_renderer(INKLING_MINI, "tml_v0")
    arm = os.getenv("ELT_COMPARE_ARM")
    if arm != "original":
        with tempfile.TemporaryDirectory() as t:
            await test_summary(renderer, Path(t))
    failed = []
    for h in sys.argv[1:] or ["spider", *CLIENTS, "codex", "claude", "swe", "openhands"]:
        b = Bridge(renderer, max_input_tokens=55296 if os.getenv("ELT_EVAL_SUMMARY") == "off" else None)
        if arm:
            from comparison_policy import configure_bridge
            b = configure_bridge(arm, h, renderer, 55296)
        await b.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                try:
                    await one(h, b, Path(d))
                except Exception as err:
                    print(h, "failed", type(err).__name__, str(err)[:120], flush=True)
                    failed.append(h)
                    for f in Path(d).glob("*"):
                        if f.is_file() and f.suffix in (".log", ".err"):
                            text = f.read_text().replace(b.token, "[key]")
                            if f.name == "swe.log":
                                print(
                                    "\n".join(
                                        x[:230]
                                        for x in text.splitlines()
                                        if any(
                                            w in x.lower()
                                            for w in [
                                                "fail",
                                                "warn",
                                                "error",
                                                "submit",
                                                "invalid",
                                                "not found",
                                            ]
                                        )
                                    )[-3500:],
                                    flush=True,
                                )
                            else:
                                print(f.name, text[-520:], flush=True)
        finally:
            await b.close()
    if failed:
        raise SystemExit("Fixture failures " + str(failed))


if __name__ == "__main__":
    asyncio.run(main())
