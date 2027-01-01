"""Use pinned tokenizers, real tool schemas and scripted model replies only."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from elt_environment.env import cached_renderer
from elt_environment.protocol import parse_request
from tinker_cookbook import model_info

import elt_suite
from comparison_policy import ARMS
from verify_comparison_gateway import exercise


async def main():
    catalog = json.loads((elt_suite.ENV / "pilot/model_catalog.json").read_text())
    for tag, (model, preset) in catalog.items():
        assert preset in model_info.get_recommended_renderer_names(model)
        renderer = cached_renderer(model, preset)
        schema = {"type": "object", "properties": {"code": {"type": "string"}}}
        tool = {"name": "bash", "description": "Run a command", "parameters": schema}
        for protocol, body in (
            (
                "chat",
                {
                    "messages": [{"role": "user", "content": "List the tables"}],
                    "tools": [{"type": "function", "function": tool}],
                },
            ),
            (
                "responses",
                {
                    "input": [{"role": "user", "content": "List the tables"}],
                    "tools": [dict(type="function", **tool)],
                },
            ),
        ):
            observation = parse_request(protocol, body).render(
                renderer, max_input_tokens=55296
            )
            assert 0 < observation.length < 55296
            print("RENDER", tag, protocol, observation.length)
        if tag == "inkling-2-mini":
            continue
        for limit in (100, 300):
            for arm in ARMS:
                with TemporaryDirectory() as d:
                    await exercise(
                        arm,
                        Path(d),
                        renderer,
                        limit=limit,
                        checkpoint=model,
                        preset=preset,
                    )
                    rec = json.loads((Path(d) / "sampler_settings.json").read_text())
                    assert (rec["model"], rec["renderer"], rec["max_turns"]) == (
                        model,
                        preset,
                        limit,
                    )
                    print("CHECK", tag, arm, limit)


if __name__ == "__main__":
    asyncio.run(main())
