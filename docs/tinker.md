# Set up Tinker

Start in the ELT-Eval root after [installing ELT-Eval](../README.md). Tinker supplies the model for Codex, SWE-agent, Claude or OpenHands. Use Codex for the first run.

## 1. Install the bridge

Install `uv` and use Python 3.12 for ELT-Environment. Its local dependency, ELT-taskgen, must sit beside it. Skip either clone if you already have that checkout.

```bash
git clone https://github.com/wlu03/ELT-taskgen.git ../ELT-taskgen
git clone https://github.com/wlu03/ELT-Environment.git ../ELT-Environment
(cd ../ELT-Environment && uv sync --locked --python 3.12)
```

Keep ELT-Eval’s virtual environment active. The gateway launches ELT-Environment’s Python separately.

## 2. Add the API key

Open `ELT-Eval/.env` and add the following line with your real key. Add `TINKER_PROJECT_ID` only if your account requires it.

```dotenv
TINKER_API_KEY=replace_with_your_key
```

The gateway checks shell variables first, then ELT-Eval’s `.env`, then ELT-Environment’s `.env`. Keep keys out of Git. The agent and grader containers receive no Tinker credentials.

## 3. Check the setup without inference

This checks local imports, key presence and model configuration. Only a live request can confirm account access.

```bash
PYTHONPATH=agents python - <<'CHECK'
import os, subprocess
from pathlib import Path
from tinker_backend import _environment, tinker_model
root = Path(os.getenv("ELT_ENVIRONMENT_ROOT", "../ELT-Environment")).resolve()
python = os.getenv("ELT_EVAL_TINKER_PYTHON", str(root / ".venv/bin/python"))
subprocess.run([python, "-c", """
import sys, tinker
from elt_environment.bridge import Bridge
from elt_environment.protocol import completion
from tinker_cookbook import model_info, renderers
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.tokenizer_utils import get_tokenizer
print(sys.argv[1], model_info.get_recommended_renderer_names(sys.argv[1]))
""", tinker_model("smoke-qwen")], env=_environment(root), check=True)
CHECK
```

**Expected output** includes `Qwen/Qwen3.5-4B` and `qwen3_5`.

## 4. Choose a model

Return to the [first task](../README.md#3-run-one-task). Replace `smoke-qwen` with your choice.

| `--model` value | Model |
| --- | --- |
| `smoke-qwen` | `Qwen/Qwen3.5-4B` |
| `inkling-mini` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` |
| `tinker:Qwen/Qwen3-8B` | Example of the `tinker:MODEL_ID` format |

## If startup fails

Open `model.log` in the attempt directory. Check `model_usage.jsonl` for recorded samples.

| Setting | When to use it |
| --- | --- |
| `ELT_ENVIRONMENT_ROOT` | Your ELT-Environment checkout is elsewhere. Use an absolute path. |
| `ELT_EVAL_TINKER_PYTHON` | The bridge uses a different Python executable. |
| `ELT_EVAL_TINKER_DEPS` | You maintain a separate dependency directory. The gateway also checks `.state/elt-eval-tinker` under ELT-Environment before its installed packages. |
| `ELT_EVAL_TINKER_RENDERER` | You need a specific renderer instead of automatic selection. |

## Optional PipelineBench example

Install [SWE-agent](reference.md#agents-and-models) first.

```bash
ELT_EVAL_TINKER_RENDERER=qwen3_5 python run.py --benchmark pipelinebench \
  --task broken_csv_ingestion --agent swe --model tinker:Qwen/Qwen3.5-9B --max-turns 20
```
