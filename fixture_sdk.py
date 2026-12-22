"""Run only an empty container fixture against the supplied loopback test bridge."""

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path


def main():
    cfg = json.load(sys.stdin)
    h = cfg["agent"]
    if h not in ("claude", "swe", "openhands", "codex"):
        raise ValueError(h)
    root = Path(__file__).resolve().parent.parent / "ELT-Environment"
    if h == "openhands":
        sys.path.insert(1, str(root / ".state/openhands-1.66.0/lib/python3.12/site-packages"))
    if h == "claude":
        sys.path.append(str(root / ".state/workers/lib/python3.12/site-packages"))
    os.environ.update(
        ELT_EVAL_SWE_PYTHON=str(root / ".state/swe/bin/python"),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        OPENHANDS_SUPPRESS_BANNER="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent / "agents"))
    import tinker_backend

    @asynccontextmanager
    async def fake(*args, **kwargs):
        assert cfg["endpoint"]["url"].startswith("http://127.0.0.1:")
        yield dict(
            cfg["endpoint"],
            model=tinker_backend.INKLING_MINI,
            usage_log=str(Path(cfg["output"]) / "empty.log"),
        )

    tinker_backend.model_endpoint = fake
    import runner

    with runner.agent_options(runner.AgentOptions(h, 4, 10240)):
        result = runner.run_agent(
            cfg["container"],
            "Offline interaction test. Return DONE.",
            "/workspace",
            cfg["output"],
            "inkling-mini",
            timeout=140,
        )
    print(json.dumps({x: result.get(x) for x in ["finished", "exit_status"]}))


if __name__ == "__main__":
    main()
