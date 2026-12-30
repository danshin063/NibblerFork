#!/usr/bin/env python3
"""humaneval.py - HumanEval+ (164 Python tasks, EvalPlus' v0.1.10 tests): a server writes the functions, their tests run in a sandbox.

  humaneval.py score <answers.jsonl> [...]    runs the tests of answers that tools/compare.py saved, and compares the files
  humaneval.py selftest                       the dataset's own solutions: all 164 must pass
      --data <HumanEvalPlus.jsonl.gz>         default: toolchain/downloads/HumanEvalPlus.jsonl.gz

A model's program is foreign code: it runs only inside bubblewrap (bwrap), without network, without your files, with limits on time
and memory. Without bwrap nothing is run: the answers are kept, and can be scored on another machine.
"""
import gzip, json, os, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../toolchain/downloads/HumanEvalPlus.jsonl.gz")

# Inside the sandbox. The expected answers come from the dataset's own solution, run on a copy of the same input.
JUDGE = r'''
import copy, json, math, resource, sys, time
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
t = json.load(open("/job/task.json"))
real, sys.stdout = sys.stdout, open("/dev/null", "w")
def verdict(s):
    real.write("\nVERDICT " + s + "\n"); real.flush(); sys.exit(0)
def load(src):
    g = {"__name__": "task"}
    exec(compile(src, "task", "exec"), g)
    return g[t["entry_point"]]
def same(a, b, tol):
    if isinstance(b, float) or isinstance(a, float):
        try:
            return a == b or (a != a and b != b) or abs(a - b) <= max(tol, 1e-6) + 1e-7 * abs(b)
        except Exception:
            return False
    if isinstance(b, (list, tuple)) and isinstance(a, (list, tuple)) and any(isinstance(x, float) for x in b):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return a == b
ref = load(t["prompt"] + t["canonical_solution"])
try:
    f = load(t["program"])
except BaseException as e:
    verdict("does not load: " + type(e).__name__)
for kind in ("base_input", "plus_input"):
    for args in t[kind]:
        t0 = time.time(); want = ref(*copy.deepcopy(args)); limit = max(2.0, 8 * (time.time() - t0))
        t0 = time.time()
        try:
            got = f(*copy.deepcopy(args))
        except BaseException as e:
            verdict(kind[:4] + " raises " + type(e).__name__)
        if time.time() - t0 > limit:
            verdict(kind[:4] + " too slow")
        if t["task_id"] == "HumanEval/32":     # a root of a polynomial: any root will do
            try:
                good = abs(sum(c * math.pow(got, i) for i, c in enumerate(args[0]))) <= 1e-4
            except Exception:
                good = False
        else:
            try:
                good = bool(same(got, want, t["atol"]))
            except Exception:
                good = False
        if not good:
            verdict(kind[:4] + " wrong answer")
verdict("pass")
'''


def tasks(path=DATA):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def question(t):
    return ("Complete this Python function. Use the standard library only. Answer with one Python code block that holds the whole "
            "program: the imports, the function with its signature and any helpers. No tests, no explanations.\n\n```python\n%s\n```" % t["prompt"].strip())


def program(text, t):
    """the code of an answer: its last code block that defines the function"""
    blocks = re.findall(r"```(?:[Pp]ython|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S) or [text]
    name = re.compile(r"def\s+%s\s*\(" % re.escape(t["entry_point"]))
    body = next((b for b in reversed(blocks) if name.search(b)), blocks[-1])
    # what the prompt gives before the function (imports, helpers) is there too, as in the original test
    head = t["prompt"][:t["prompt"].rfind("def " + t["entry_point"])]
    return head + "\n" + body


def sandbox():
    b = shutil.which("bwrap")
    if not b:
        return None
    cmd = [b, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev",
           "--tmpfs", "/tmp", "--chdir", "/tmp"]
    for d in ("/bin", "/lib", "/lib64", "/sbin"):
        if os.path.islink(d):
            cmd += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    try:
        ok = subprocess.run(cmd + ["/usr/bin/python3", "-I", "-c", "print(6 * 7)"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return cmd if ok.stdout.strip() == "42" else None


def judge(box, t, code):
    d = tempfile.mkdtemp(prefix="humaneval-")
    try:
        with open(os.path.join(d, "task.json"), "w") as f:
            json.dump(dict(t, program=code), f)
        with open(os.path.join(d, "judge.py"), "w") as f:
            f.write(JUDGE)
        try:
            r = subprocess.run(box + ["--ro-bind", d, "/job", "/usr/bin/python3", "-I", "/job/judge.py"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, errors="replace", timeout=90)
        except subprocess.TimeoutExpired:
            return "no end within 90 s"
        m = re.findall(r"^VERDICT (.*)$", r.stdout, re.M)
        return m[-1] if m else "died (%d)" % r.returncode
    finally:
        for n in ("task.json", "judge.py"):
            if os.path.exists(os.path.join(d, n)):
                os.unlink(os.path.join(d, n))
        os.rmdir(d)


def score(answers, data):
    """answers: {task id: text}; None without a sandbox, else {task id: verdict}"""
    box = sandbox()
    if not box:
        return None
    ts = [t for t in tasks(data) if t["task_id"] in answers]
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        return dict(zip((t["task_id"] for t in ts), ex.map(lambda t: judge(box, t, program(answers[t["task_id"]], t)), ts)))


def run(client, path, data, limit=8000):
    """asks the server all the tasks, four at a time, writes the answers to `path`"""
    ts, t0 = tasks(data), time.time()
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda t: client.ask(question(t), limit), ts))
    with open(path, "w") as f:
        for t, a in zip(ts, got):
            f.write(json.dumps({"task_id": t["task_id"], "text": a.get("text", ""), "error": a.get("error"), "wrote": a.get("wrote")}) + "\n")
    lost = sum(1 for a in got if "error" in a)
    out = {"tasks": len(ts), "lost": lost, "seconds": time.time() - t0, "tokens": sum(a.get("wrote") or 0 for a in got)}
    v = score({t["task_id"]: a.get("text", "") for t, a in zip(ts, got)}, data)
    if v is not None:
        out["passed"], out["failed"] = sum(x == "pass" for x in v.values()), {k: x for k, x in v.items() if x != "pass"}
    return out


def main(argv):
    data = DATA
    if "--data" in argv:
        i = argv.index("--data")
        data = argv[i + 1]
        del argv[i:i + 2]
    if argv[:1] == ["selftest"]:
        v = score({t["task_id"]: "```python\n" + t["prompt"] + t["canonical_solution"] + "\n```" for t in tasks(data)}, data)
        wrong = score({t["task_id"]: "```python\ndef %s(*a):\n    return None\n```" % t["entry_point"] for t in tasks(data)}, data)
        if v is None:
            print("no bwrap here")
            return 2
        bad = {k: x for k, x in v.items() if x != "pass"}
        fooled = [k for k, x in wrong.items() if x == "pass"]
        print("the dataset's solutions: %d of %d pass %s; a function that returns None passes %s" % (len(v) - len(bad), len(v), bad or "", fooled or "nowhere"))
        return 1 if bad or fooled else 0
    if argv[:1] != ["score"] or len(argv) < 2:
        print(__doc__)
        return 2
    seen = {}
    for path in argv[1:]:
        with open(path) as f:
            v = score({a["task_id"]: a["text"] for a in map(json.loads, f)}, data)
        if v is None:
            print("no bwrap here: nothing was run")
            return 2
        seen[path] = v
        print("%s: %d of %d" % (os.path.basename(path), sum(x == "pass" for x in v.values()), len(v)))
        for k, x in v.items():
            if x != "pass":
                print("   %-14s %s" % (k, x))
    first = argv[1]
    for path in argv[2:]:
        a, b = seen[first], seen[path]
        print("%s against %s: only the first passes %d, only the second %d" % (os.path.basename(first), os.path.basename(path),
              sum(a[k] == "pass" != b.get(k) for k in a), sum(b.get(k) == "pass" != a[k] for k in a)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
