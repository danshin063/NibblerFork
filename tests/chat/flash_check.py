#!/usr/bin/env python3
"""flash_check.py <flash_dump> <folder>: prompts of Qwen3.8-Flash-Next as Nibbler writes them against the checkpoint's own
chat_template.jinja (Jinja2) and tokenizer.json (tokenizers). <folder> holds these two, tiktoken.model and tokenizer_config.json."""
import json, os, random, subprocess, sys, tempfile
import jinja2, jinja2.sandbox, tokenizers
dump, folder = sys.argv[1:3]
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
def refuse(m): raise jinja2.TemplateError(m)
env.globals["raise_exception"] = refuse
env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
template = env.from_string(open(os.path.join(folder, "chat_template.jinja"), encoding="utf-8").read())
tok = tokenizers.Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
rng = random.Random(7)
T = ["Hello", "What is 2 + 2?", "  spaces around  ", "ends with a dot.", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043a\u0430\u043a \u0434\u0435\u043b\u0430?\n\n\u0412\u0442\u043e\u0440\u043e\u0439 \u0430\u0431\u0437\u0430\u0446.", "```cpp\nint main() {}\n```", "\n\nleading newlines", "a\n", "...", "日本語のテキスト。", "x = {'a': 1}\n\n\n", "- list\n- of\n- things:", "trailing colon:", "1234567890", "(parenthesis)\r\n", "🙂 emoji 🙂", ""]
tool = lambda n: {"type": "function", "function": {"name": n, "description": "Finds «%s»." % n, "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}, "required": ["q"]}}}
img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
cases = []
for i in range(600):
    r, m = {}, []
    if rng.random() < .5: m.append({"role": "system", "content": rng.choice(T)})
    for _ in range(rng.randint(1, 4)):
        c = rng.choice(T)
        if rng.random() < .2: c = [{"type": "text", "text": rng.choice(T)}, img, {"type": "text", "text": rng.choice(T)}][:rng.randint(1, 3)]
        m.append({"role": "user", "content": c})
        if rng.random() < .7:
            a = {"role": "assistant", "content": rng.choice(T)}
            if rng.random() < .6: a["reasoning_content"] = rng.choice(T)
            n = rng.choice([0, 0, 1, 2, 3])
            if n: a["tool_calls"] = [{"id": "c%d" % k, "type": "function", "function": {"name": "find", "arguments": rng.choice([{}, {"q": rng.choice(T)}, {"q": "é\n", "n": 5, "o": {"k": [1, None, True]}}])}} for k in range(n)]
            m.append(a)
            for k in range(n): m.append({"role": "tool", "tool_call_id": "c%d" % k, "content": rng.choice(T)})
    if m[-1]["role"] == "assistant": m.append({"role": "user", "content": "Go on."})
    r["messages"] = m
    if rng.random() < .5: r["tools"] = [tool("find"), tool("read")][:rng.randint(1, 2)]
    e = rng.choice(["xhigh", "low", "medium", "off"])
    if e == "off": r["chat_template_kwargs"] = {"enable_thinking": False}
    else: r["reasoning_effort"] = e
    if rng.random() < .3: r.setdefault("chat_template_kwargs", {})["preserve_thinking"] = False
    cases.append({"request": r, "generation": rng.random() < .8})
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f: json.dump(cases, f)
got = [json.loads(x) for x in subprocess.run([dump, folder, f.name], check=True, capture_output=True, text=True).stdout.splitlines()]
os.unlink(f.name)
assert len(got) == len(cases)
bad = 0
for c, g in zip(cases, got):
    r = c["request"]; kw = dict(r.get("chat_template_kwargs", {}))
    if "reasoning_effort" in r: kw["reasoning_effort"] = r["reasoning_effort"]
    want = template.render(messages=r["messages"], tools=r.get("tools"), add_generation_prompt=c["generation"], **kw)
    ids = tok.encode(want, add_special_tokens=False).ids
    if g.get("text") != want or g.get("ids") != ids:
        bad += 1
        if bad <= 3:
            t = g.get("text", "REFUSED"); k = next((i for i in range(min(len(t), len(want))) if t[i] != want[i]), min(len(t), len(want)))
            print("DIFFERS text" if t != want else "DIFFERS ids", "at", k, "\n  ours ", repr(t[max(0, k - 60):k + 80]), "\n  theirs", repr(want[max(0, k - 60):k + 80]))
            if t == want:
                j = next(i for i in range(len(ids)) if i >= len(g["ids"]) or g["ids"][i] != ids[i]); print("  ids", g["ids"][j-2:j+4], ids[j-2:j+4], repr(tok.decode(ids[j-2:j+4], skip_special_tokens=False)))
print("flash_check: %d prompts, %d differ, %d tokens compared" % (len(cases), bad, sum(len(g.get("ids", [])) for g in got)))
sys.exit(bad != 0)
