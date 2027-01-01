"""Offline gateway regression, using the production TML renderer and a scripted sampler."""

import asyncio
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
import tinker
from elt_environment import pilot_trace
from elt_environment.env import cached_renderer
from elt_environment.protocol import call
from tinker_cookbook import completers, renderers

from comparison_policy import ARMS
from tinker_backend import INKLING_MINI, _serve


async def exercise(arm, root, renderer, marker=False, limit=300, boundary=False, checkpoint=INKLING_MINI, preset="tml_v0"):
    prompt = "You are a conversation summarizer" if marker else "Plan a change"
    replies = [
        {
            "role": "assistant",
            "content": [
                dict(type="thinking", thinking="fixture exposed field"),
                dict(type="text", text="I will inspect the table."),
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call("submit", {"message": "out.duckdb"})],
        },
    ]
    samples = []

    class Stub:
        async def create_sampling_client(self, **kw):
            return self

        async def __call__(self, observation, stops):
            samples.append(observation.length)
            return SimpleNamespace(stop_reason="stop", tokens=[len(samples)])

    config = dict(
        model=checkpoint,
        renderer=preset,
        turns=limit,
        max_tokens=10240,
        context_length=65536,
        temperature=1.0,
        summarization=ARMS[arm],
        usage_log=str(root / "model_usage.jsonl"),
    )

    def fake_parse(tokens):
        return replies[0 if boundary else tokens[0] - 1], SimpleNamespace(is_clean=True)

    stream = io.StringIO()
    env = dict(
        ELT_COMPARE_ARM=arm,
        ELT_EVAL_HARNESS="pi",
        ELT_EVAL_PROFILE="pilot1",
        ELT_EVAL_REPAIRS="native-repair-v2",
    )
    with (
        patch.dict(os.environ, env),
        patch.object(tinker, "ServiceClient", return_value=Stub()),
        patch.object(completers, "TinkerTokenCompleter", return_value=Stub()),
        patch.object(renderers, "get_renderer", return_value=renderer),
        patch.object(renderer, "parse_response", side_effect=fake_parse),
        contextlib.redirect_stdout(stream),
    ):
        pilot_trace.turn = 0
        server = asyncio.create_task(_serve(config))
        try:
            while not stream.getvalue():
                await asyncio.sleep(0.01)
                if server.done():
                    await server
            endpoint = json.loads(stream.getvalue())
            req = dict(model="fixture", messages=[dict(role="user", content=prompt)])
            async with aiohttp.ClientSession() as client:
                if boundary and arm != "pilot2":
                    for i in range(limit):
                        async with client.post(
                            endpoint["url"] + "/chat/completions",
                            json=req,
                            headers={"Authorization": "Bearer " + endpoint["token"]},
                        ) as response:
                            assert response.status == 200, (i, response.status)
                            await response.read()
                            assert len(samples) == i + 1
                async with client.post(
                    endpoint["url"] + "/chat/completions",
                    json=req,
                    headers={"Authorization": "Bearer " + endpoint["token"]},
                ) as response:
                    data = await response.text()
                    if boundary:
                        assert response.status >= 400 and len(samples) == limit
                    elif marker and arm != "original":
                        assert response.status == 400 and not samples
                    elif limit == 1 and arm == "pilot2":
                        assert response.status >= 400 and len(samples) == 1
                    else:
                        assert response.status == 200, data[:130]
                        text = json.loads(data)["choices"][0]["message"]["content"]
                        assert text == (
                            "out.duckdb"
                            if arm == "pilot2"
                            else "I will inspect the table."
                        ), text
                        assert len(samples) == (2 if arm == "pilot2" else 1)
                        assert (root / "finish_action.json").exists() == (
                            arm == "pilot2"
                        )
        finally:
            server.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await server
    trace = root / "pilot_trace"
    requests = (trace / "model_requests.jsonl").read_text()
    assert "fixture exposed field" not in requests
    if samples:
        assert "fixture exposed field" in (trace / "reasoning.jsonl").read_text()
    if marker:
        assert '"kind": "summarization"' in (trace / "context_events.jsonl").read_text()
    if arm == "pilot2" and limit == 300 and not marker:
        assert (
            "I will inspect the table" in requests
            and "reasoning_continuation" in requests
        )
    if limit == 1 or boundary:
        assert "max_turns_exceeded" in (trace / "trajectory.jsonl").read_text()
    for path in trace.glob("*.jsonl"):
        assert endpoint["token"] not in path.read_text()
        for line in path.read_text().splitlines():
            json.loads(line)
    print(
        "PASS",
        arm,
        "summary marker",
        marker,
        "turn cap",
        limit,
        "samples",
        len(samples),
        flush=True,
    )


async def main():
    renderer = cached_renderer(INKLING_MINI, "tml_v0")
    for arm in ARMS:
        with tempfile.TemporaryDirectory() as d:
            await exercise(arm, Path(d), renderer, boundary=True)
        for marker in (False, True):
            with tempfile.TemporaryDirectory() as d:
                await exercise(arm, Path(d), renderer, marker)
    with tempfile.TemporaryDirectory() as d:
        await exercise("pilot2", Path(d), renderer, limit=1)


if __name__ == "__main__":
    asyncio.run(main())
