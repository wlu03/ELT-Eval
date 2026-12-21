"""Use Spider's action parser, observation history and native loop against a prepared DuckDB task."""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

cfg = json.load(sys.stdin)


def call(args):
    r = urllib.request.Request(
        cfg["url"] + "/chat/completions",
        data=json.dumps(args).encode(),
        headers={"Authorization": "Bearer " + cfg["token"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=300) as res:
        reply = json.load(res)["choices"][0]["message"]
        return True, reply.get("content", ""), 0


sys.modules["spider_agent.agent.models"] = SimpleNamespace(call_llm=call)
sys.path.insert(0, cfg["source"])
from spider_agent.agent.agents import Bash, CreateFile, EditFile, PromptAgent, Terminate


class Env:
    task_config = {"instruction": cfg["prompt"]}

    def step(self, action):
        if isinstance(action, Terminate):
            return "Terminate", True
        if isinstance(action, Bash):
            argv = ["bash", "-lc", action.code]
            text = ""
        elif isinstance(action, (CreateFile, EditFile)):
            argv = [
                "python3",
                "-c",
                "import sys,pathlib; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(exist_ok=True,parents=True); p.write_text(sys.stdin.read())",
                action.filepath,
            ]
            text = action.code
        else:
            return "Unsupported action", False
        result = subprocess.run(
            ["docker", "exec", "-i", "-w", cfg["cwd"], cfg["container"], *argv],
            text=True,
            input=text,
            capture_output=True,
            errors="replace",
            timeout=120,
        )
        obs = f"Exit code {result.returncode}\n" + result.stdout + result.stderr
        with Path(cfg["log"]).open("a") as f:
            f.write(json.dumps(dict(action=str(action), observation=obs)) + "\n")
        return obs, False


agent = PromptAgent(
    model="elt-inkling", max_tokens=cfg["max_tokens"], max_steps=cfg["max_turns"], max_memory_length=25
)
agent.work_dir = cfg["cwd"]
agent.set_env_and_task(Env())
agent._AVAILABLE_ACTION_CLASSES = [Bash, CreateFile, EditFile, Terminate]
agent.system_message = (
    "Use only these actions in the prepared DuckDB project "
    + cfg["cwd"]
    + ". Reply with Action: followed by one action.\n"
    + "".join(t.get_action_description() for t in agent._AVAILABLE_ACTION_CLASSES)
    + "\n"
    + cfg["prompt"]
)
agent.history_messages[0]["content"][0]["text"] = agent.system_message
done, answer = agent.run()
print(json.dumps(dict(finished=done, result=answer, exit_status="submitted" if done else "incomplete")))
