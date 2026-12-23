import json
import random
import re
from model import rows, SEED
from score import norm_calls

MAX_NEW = 256
BATCH = 8
INSTRUCTION = (
    'Choose the tools needed for the request. Return only a JSON array of '
    '{"name":"function_name","arguments":{}} objects. Use the exact names and '
    'parameter types. Include all requested calls, including repeated calls. '
    'Do not invent arguments or include unrequested defaults. If no available '
    'tool matches, return []. No explanation or markdown.'
)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def user(x):
    return {"role": "user", "content": "Tools: " + compact(x["tools"]) + "\nRequest: " + x["query"]}


def prompt(tok, x, demos=()):
    messages = [{"role": "system", "content": INSTRUCTION}]
    for item in demos:
        messages.extend([user(item), {"role": "assistant", "content": compact(item["answers"])}])
    messages.append(user(x))
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def removed(x):
    wanted = {a["name"] for a in x["answers"]}
    return dict(x, tools=[t for t in x["tools"] if t["name"] not in wanted], answers=[])


def augment(data):
    # Keep every positive. A quarter as many extra examples gives 20% negatives.
    # An empty tool menu would make the task trivially easy.
    pool = [y for y in map(removed, data) if y["tools"]]
    return data + random.Random(SEED+1).sample(pool, len(data)//4)


def examples():
    index = {x["id"]: x for x in rows("data/train.jsonl")}
    return [index["tr_1753"], index["tr_1839"], removed(index["tr_2124"])]


def prediction(uid, text):
    s = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S | re.I)
    if fence:
        s = fence.group(1)
    try:
        calls = json.loads(s)
        compact(calls)  # Reject NaN and infinity.
        if norm_calls(calls) is None:
            calls = None
    except (ValueError, TypeError, RecursionError):
        calls = None
    return {"id": uid, "calls": calls}
