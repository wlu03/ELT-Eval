"""Encode the four existing Spider actions as single structured calls."""
import json

ACTIONS = {
    "Bash": ("Run a Bash command in the project directory.", ("code",)),
    "CreateFile": ("Create a file with the complete code as its contents.", ("filepath", "code")),
    "EditFile": ("Replace the named file with the complete updated code.", ("filepath", "code")),
    "Terminate": ("Use Spider's native final answer. For Spider2-DBT supply only the DuckDB filename.", ("output",)),
}

TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {
            "type": "object", "properties": {k: {"type": "string"} for k in keys},
            "required": list(keys), "additionalProperties": False,
        },
    }} for name, (description, keys) in ACTIONS.items()
]

GUIDANCE = (
    "Use one of the provided Spider functions per action. "
    "Use Bash with a JSON object containing the string field code, for example "
    '{"code":"pwd"}. Use JSON arguments, never Python keyword syntax in a tool call. '
    "Use Bash with Python duckdb for local SQL. Use the native Terminate output for the final answer."
)


def action_args(calls):
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("Expected one Spider action")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        raise ValueError("Expected a function call")
    fn = call.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or fn["name"] not in ACTIONS:
        raise ValueError("Unknown Spider action")
    name = fn["name"]
    fields = ACTIONS[name][1]
    if not isinstance(fn.get("arguments"), str):
        raise ValueError("Expected JSON arguments")
    args = json.loads(fn["arguments"])
    if (not isinstance(args, dict) or set(args) != set(fields)
            or not all(isinstance(v, str) and "\x00" not in v for v in args.values())):
        raise ValueError("Invalid Spider arguments")
    return name, args


def retry_observation(obs):
    """Give a concrete quoting example on the native parser's existing retry."""
    if obs != "Failed to parse action from response, make sure you provide a valid action.":
        return obs
    return (obs + " Use a structured function call instead of a text Action. "
            "For example, call Bash with the following JSON arguments: "
            + json.dumps({"code": "printf '%s' \"hello\""}))
