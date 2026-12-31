#!/usr/bin/env python3
"""compare.py - the same model on several servers on the same card, one after the other. The same requests, and every time is taken
here, at the client, from the same stream of events. tools/cmp170hx.sh compare runs it.

  Qwen4-35B-A3B          llama.cpp, vLLM and Nibbler on the same NVFP4 checkpoint (llama.cpp: converted to GGUF, the values unchanged),
                         each without drafts and with the same drafter; Nibbler also without its own savings on the other weights.
                         From these the last table: how much of Nibbler's speed comes from what
  Qwen3.8-Flash-Next     Strata, vLLM, Nibbler; vLLM and Nibbler read the same NVFP4 files
  --ollama               only Ollama, both models as its library has them (Q4_K_M)

  code, prose, russian,  one request: tokens per second from the first token to the last, over all tokens of three requests;
  edit                   edit: a source file given back with a small change, where drafts copied from the prompt help
  reading                a text of records with three codes to find: the prompt's tokens over the time to the first token
  four at once           four different tasks together: all their tokens over the time they took
  next question          a second question about a text already read: the time to the first token (the conversation cache)

It starts Strata with the command its owner uses and always stops it again. Strata's weights differ (Unsloth's UD-Q5_K_XL), so its
texts differ too. vLLM has no NVFP4 arithmetic for this card either: it runs the 4-bit weights with 16-bit activations (Marlin).
Every server gets the same unmeasured requests first, so that programs compiled at the first use do not count. A server too slow for a long text is spared the longer ones; that is said, not hidden.
"""
import argparse, hashlib, json, math, os, random, re, shutil, signal, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accuracy
import stress
import humaneval

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def prompts():
    with open(os.path.join(ROOT, "src/json/utf8.cpp"), encoding="utf-8") as f:
        source = f.read()[:5000]
    give = "Here is a source file.\n\n```cpp\n" + source + "\n```\n\nGive it back whole, without leaving anything out, with one change: "
    return [("code", ["Write a C++ function that merges two sorted std::vector<int> into one, with a short test in main().",
                      "Write a Python class for an LRU cache with get, put and a size limit, with docstrings and a short example.",
                      "Write a JavaScript function that parses a CSV text with quoted fields into an array of objects, with comments."]),
            ("prose", ["Write an essay of about 600 words on the history of lighthouses.", "Tell a story of about 500 words about a clockmaker who loses a key.",
                       "Explain in about 500 words how vaccines work, for a curious reader."]),
            ("russian", ["\u041e\u0431\u044a\u044f\u0441\u043d\u0438 \u043f\u043e\u0434\u0440\u043e\u0431\u043d\u043e, \u043f\u0440\u0438\u043c\u0435\u0440\u043d\u043e \u0432 400 \u0441\u043b\u043e\u0432\u0430\u0445, \u043a\u0430\u043a \u0432\u0435\u0440\u0442\u043e\u043b\u0451\u0442 \u0434\u0435\u0440\u0436\u0438\u0442\u0441\u044f \u0432 \u0432\u043e\u0437\u0434\u0443\u0445\u0435.", "\u041d\u0430\u043f\u0438\u0448\u0438 \u0440\u0430\u0441\u0441\u043a\u0430\u0437 \u043f\u0440\u0438\u043c\u0435\u0440\u043d\u043e \u043d\u0430 400 \u0441\u043b\u043e\u0432 \u043e \u0441\u043c\u043e\u0442\u0440\u0438\u0442\u0435\u043b\u0435 \u043c\u0430\u044f\u043a\u0430.",
                         "\u0420\u0430\u0441\u0441\u043a\u0430\u0436\u0438 \u043f\u0440\u0438\u043c\u0435\u0440\u043d\u043e \u0432 400 \u0441\u043b\u043e\u0432\u0430\u0445, \u043f\u043e\u0447\u0435\u043c\u0443 \u043c\u0435\u043d\u044f\u044e\u0442\u0441\u044f \u0432\u0440\u0435\u043c\u0435\u043d\u0430 \u0433\u043e\u0434\u0430."]),
            ("edit", [give + "add a one-line comment above every function.", give + "rename every local variable named i to index.",
                      give + "put the date 2026 in a comment on the first line."])]


PROMPTS = prompts()
FINAL = []     # --final: every server measured here also does the tasks of accuracy.py, and Nibbler runs with a context of 200K too
LONG = [8000, 128000, 190000]      # what is read there
TASKS = []     # --rest: "with" also does the tasks of accuracy.py, "only" does nothing else
ONLY = []      # --texts: only these kinds are written, and nothing else is measured


def chosen():
    return [(k, t) for k, t in PROMPTS if not ONLY or k in ONLY]

FOUR = ["Write a Python class for a binary heap with push and pop, with comments.", "Write an essay of about 300 words on bridges.",
        "Explain in about 300 words how a refrigerator works.", "Write a C function that reverses the words of a string in place."]


class Run:
    def __init__(self, url, model):
        self.url, self.model = url, model

    def ask(self, content, limit, timeout=900):
        """content: a question, or a list of messages"""
        messages = content if isinstance(content, list) else [{"role": "user", "content": content}]
        body = {"model": self.model, "temperature": 0, "max_tokens": limit, "stream": True, "reasoning_effort": "low",
                "stream_options": {"include_usage": True}, "messages": messages}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0, first, last, usage, text, pieces = time.perf_counter(), None, None, {}, "", 0
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for line in r:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    e = json.loads(data)
                    if e.get("error"):
                        return {"error": str(e["error"])[:300]}
                    usage = e.get("usage") or usage
                    for c in e.get("choices") or []:
                        d = c.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                            last = time.perf_counter()
                            first = first or last
                            pieces += 1
                            text += d.get("content") or ""
                    if time.perf_counter() - t0 > timeout:
                        return {"error": "no end after %d s" % timeout}
        except urllib.error.HTTPError as e:
            return {"error": "HTTP %d: %s" % (e.code, e.read()[:300].decode("utf-8", "replace"))}
        except (OSError, ValueError) as e:
            return {"error": "%s: %s" % (type(e).__name__, e)}
        if first is None:
            return {"error": "no text came"}
        n = int(usage.get("completion_tokens") or 0)
        return {"text": text, "first_s": first - t0, "write_s": last - first, "all_s": last - t0, "wrote": n or pieces, "counted": bool(n),
                "read": int(usage.get("prompt_tokens") or 0), "begin": t0, "end": last}


def records(rng, n):
    codes = [rng.randrange(10000, 100000) for _ in range(n)]
    start = rng.randrange(1, 900000)
    picks = [int(n * a) for a in (0.03, 0.5, 0.97)]
    text = "Here is a list of records.\n\n" + "".join(stress.record(start + i, c) for i, c in enumerate(codes))
    ask = lambda ps: "\nWhich codes do the records %s have? Answer with the codes only, in this order, separated by spaces." % ", ".join("%06d" % (start + p) for p in ps)
    return text, ask, codes, picks


def right(text, codes, picks):
    at = 0
    for p in picks:
        m = re.compile(r"(?<!\d)%d(?!\d)" % codes[p]).search(text.replace(",", ""), at)
        if not m:
            return False
        at = m.end()
    return True


def tasks(run, out):
    """the tasks of accuracy.py, each with one right answer"""
    t = out["accuracy"] = accuracy.run(run, records, right)
    print("  tasks with one answer: " + ", ".join("%s %d of %d" % (k, v["right"], v["of"]) for k, v in t.items() if k != "seconds") + ", %.0f s" % t["seconds"], flush=True)
    for k, v in t.items():
        for w in v["wrong"] if k != "seconds" else []:
            print("    %s, %s: %s" % (k, w["task"], w["answer"][-160:].replace("\n", " | ")), flush=True)
    lost = sum(1 for k, v in t.items() if k != "seconds" for w in v["wrong"] if re.match(r"HTTP \d|\w+(Error|Exception): |no text came|no end after", w["answer"]))
    if lost:
        out["errors"].append("tasks: %d without an answer" % lost)


def measure(run, sizes, patience, exam=None):
    out, rng = {"errors": []}, random.Random(11)

    def failed(what, a):
        if "error" in a:
            out["errors"].append("%s: %s" % (what, a["error"]))
            print("  FAIL %s: %s" % (what, a["error"]), flush=True)
        return "error" in a

    if failed("first request", run.ask("Say hello.", 100)):
        return out
    a = run.ask("What is 17 * 23? Answer with the number.", 2000)
    if not failed("17 * 23", a):
        out["arithmetic"] = "391" in a["text"]
        print("  17 * 23: %s" % ("right" if out["arithmetic"] else "WRONG: " + a["text"][-200:]), flush=True)
    # not measured: what a server compiles or allocates at the first use
    text, ask, _, picks = records(random.Random(5), 360)
    failed("warm-up", run.ask(text + ask(picks), 300, timeout=2 * patience + 300))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda n: run.ask("Count from %d to %d." % (n, n + 60), 200), (1, 200, 400, 600)))
    if TASKS == ["only"]:
        tasks(run, out)
        return out
    for kind, texts in chosen():
        v, tokens, seconds = [], 0, 0.0
        for text in texts:
            a = run.ask(text, 700)
            if failed(kind, a):
                break
            v.append((a["wrote"] - 1) / max(a["write_s"], 1e-6))
            tokens, seconds = tokens + a["wrote"] - 1, seconds + a["write_s"]
        if v:
            out[kind] = {"tok_s": tokens / max(seconds, 1e-6), "runs": v, "counted": a["counted"]}
            print("  %-8s %6.1f tok/s  (%s)%s" % (kind, out[kind]["tok_s"], ", ".join("%.1f" % x for x in v), "" if a["counted"] else "  no usage: pieces of text counted"), flush=True)
    got, more = [{"error": ""}], not ONLY or max(sizes) > 8000      # --texts: a row with a long text also shows that the memory holds
    if more:
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda q: run.ask(q, 600), FOUR))
    if more and not any(failed("four at once", a) for a in got):
        s = max(a["end"] for a in got) - min(a["begin"] for a in got)
        out["four"] = {"tok_s": sum(a["wrote"] for a in got) / s, "seconds": s}
        print("  four at once: %.1f tok/s together, %.1f s" % (out["four"]["tok_s"], s), flush=True)
    last = None
    out["reading"], speed, per = {}, None, 22.0    # tokens per record, corrected by the first answer
    for tokens in sizes if more else []:
        if speed and tokens / speed > patience:
            print("  reading %d tokens: left out, it would take about %.0f s" % (tokens, tokens / speed), flush=True)
            out["reading"][tokens] = {"left_out_s": tokens / speed}
            continue
        n = int(tokens / per)
        text, ask, codes, picks = records(rng, n)
        a = run.ask(text + ask(picks), 1500, timeout=2 * patience + 300)
        if failed("reading %d" % tokens, a):
            continue
        if a["read"]:
            per = a["read"] / n
        read = a["read"] or tokens
        speed = read / a["first_s"]
        ok = right(a["text"], codes, picks)
        last = [text, ask, codes, a["text"], picks, n]
        r = out["reading"][tokens] = {"tokens": read, "first_s": a["first_s"], "tok_s": speed, "right": ok}
        picks2 = [int(n * x) for x in (0.2, 0.6, 0.8)]
        b = run.ask([{"role": "user", "content": text + ask(picks)}, {"role": "assistant", "content": a["text"]},
                     {"role": "user", "content": ask(picks2).strip()}], 1500, timeout=2 * patience + 300)
        if not failed("next question after %d" % tokens, b):
            r["next_first_s"], r["next_right"] = b["first_s"], right(b["text"], codes, picks2)
        print("  reading %6d tokens: %7.0f tok/s, first token after %6.2f s, codes %s; next question: first token after %s" % (
            read, speed, a["first_s"], "right" if ok else "WRONG", "%.2f s, codes %s" % (r["next_first_s"], "right" if r["next_right"] else "WRONG") if "next_first_s" in r else "-"), flush=True)
    if more and len(sizes) > 1 and last and last[5] * per > 40000 and last[3]:
        # the long conversation again after another text has taken its place on the card: it should come back from RAM, not be read
        text, ask, codes, said, picks, n = last
        other, ask2, codes2, picks2 = records(rng, int(24000 / per))
        a = run.ask(other + ask2(picks2), 1500, timeout=2 * patience + 300)
        picks3 = [int(n * x) for x in (0.15, 0.5, 0.9)]
        b = run.ask([{"role": "user", "content": text + ask(picks)}, {"role": "assistant", "content": said},
                     {"role": "user", "content": ask(picks3).strip()}], 1500, timeout=2 * patience + 300)
        if not failed("another text", a) and not failed("back to the long one", b):
            out["back"] = {"first_s": b["first_s"], "right": right(b["text"], codes, picks3), "other_right": right(a["text"], codes2, picks2)}
            print("  back to the long text after another of %d tokens (codes %s): first token after %.2f s, codes %s" % (
                a["read"], "right" if out["back"]["other_right"] else "WRONG", b["first_s"], "right" if out["back"]["right"] else "WRONG"), flush=True)
    if TASKS == ["with"]:      # before the long exam: a server that dies in it does not take them along
        tasks(run, out)
    if exam:
        h = out["humaneval"] = humaneval.run(run, exam[0], exam[1])
        print("  HumanEval+: %s of %d, %.0f s, %d tokens%s" % (h.get("passed", "not judged (no bwrap)"), h["tasks"], h["seconds"], h["tokens"],
              ", %d requests failed" % h["lost"] if h["lost"] else ""), flush=True)
        if h["lost"]:
            out["errors"].append("HumanEval+: %d requests failed" % h["lost"])
        if FINAL:
            tasks(run, out)
    return out


def cool(below=55, seconds=240):
    """a service on the owner's machine lowers the power limit of a card above 80 C: every server starts from the same temperature"""
    t0 = time.time()
    while time.time() - t0 < seconds:
        v = stress.smi(["temperature.gpu"])
        if not v or (stress.num(v[0]) or 0) < below:
            break
        time.sleep(3)


def ram():
    """GiB of the RAM that programs may still get, and the share of the last 10 s in which nothing ran for want of memory, %"""
    with open("/proc/meminfo") as f:
        free = int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 2 ** 20
    try:
        with open("/proc/pressure/memory") as f:
            stall = float(re.search(r"full avg10=([\d.]+)", f.read())[1])
    except (OSError, TypeError):      # a kernel without pressure figures
        stall = 0.0
    return free, stall


def wait_ram(need, seconds):
    t0 = time.time()
    while ram()[0] < need:
        if time.time() - t0 > seconds:
            return False
        time.sleep(1)
    return True


class Guard:
    """The machine has no swap: a server that wants more RAM than there is stops all of it. Once a second a line goes to health.log and
    onto the disk itself, so that it is there after a reset; when the RAM runs out, the server that is measured is stopped."""
    LEAST, STALL = 5.0, 50.0      # GiB; %
    stop = None                   # what ends the server that runs now
    why = ""                      # why it was ended

    def __init__(self, args, name):
        self.path, self.name, self.quit = os.path.join(args.logs, "health.log"), name, threading.Event()

    def __enter__(self):
        Guard.stop, Guard.why = None, ""
        self.log = open(self.path, "a")
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def loop(self):
        bad, n, card = 0, 0, []
        while not self.quit.is_set():
            free, stall = ram()
            # first without the card: a driver that hangs must not keep this line from the disk
            self.write("%s  %-14s RAM free %6.1f GiB  stalled %3.0f %%" % (time.strftime("%H:%M:%S"), self.name, free, stall))
            bad = bad + 1 if free < self.LEAST or stall > self.STALL else 0
            if bad >= 3 and not Guard.why and Guard.stop:
                Guard.why = "the RAM ran out: %.1f GiB free, stalled %.0f %% of the time" % (free, stall)
                self.write("STOPPED %s: %s" % (self.name, Guard.why))
                print("FAIL   %s was stopped, %s" % (self.name, Guard.why), flush=True)
                try:
                    Guard.stop()
                except OSError as e:
                    self.write("the stop failed: %s" % e)
            if n % 5 == 0:
                card = stress.smi(["memory.used", "temperature.gpu", "power.draw", "power.limit"])
                self.write("          card: %s" % (", ".join(card) if card else "nvidia-smi does not answer"))
            n += 1
            self.quit.wait(1)

    def write(self, line):
        self.log.write(line + "\n")
        self.log.flush()
        os.fsync(self.log.fileno())

    def __exit__(self, *_):
        self.quit.set()
        self.thread.join(30)
        Guard.stop = None


def used():
    v = stress.smi(["memory.used"])
    return (stress.num(v[0]) or 0) if v else 0


def wait_free(seconds):
    t0 = time.time()
    while used() > 1500:
        if time.time() - t0 > seconds:
            return False
        time.sleep(1)
    return True


def up(url, seconds, alive, ready=None):
    """ready: a path that answers 200 only once the model is loaded"""
    t0 = time.time()
    while time.time() - t0 < seconds and alive():
        try:
            if ready:
                urllib.request.urlopen(url + ready, timeout=3).close()
            with urllib.request.urlopen(url + "/v1/models", timeout=3) as r:
                ids = [m.get("id") for m in json.load(r).get("data") or []]
                if ids:
                    return ids[0], time.time() - t0
        except (OSError, ValueError):
            pass
        time.sleep(1)
    return None, time.time() - t0


class Watch:
    """the card's memory and power while one server is measured"""

    def __enter__(self):
        self.mib, self.watt, self.hot, self.mhz, self.limit, self.quit = [], [], [], [], [], threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def loop(self):
        while not self.quit.is_set():
            v = stress.smi(["memory.used", "power.draw", "temperature.gpu", "clocks.sm", "power.limit"])
            if v and len(v) == 5:
                self.mib.append(stress.num(v[0]) or 0), self.watt.append(stress.num(v[1]) or 0)
                self.hot.append(stress.num(v[2]) or 0), self.limit.append(stress.num(v[4]) or 0)
                if self.watt[-1] > 100:      # at work: an idle card may lower its clock
                    self.mhz.append(stress.num(v[3]) or 0)
            self.quit.wait(2)

    def __exit__(self, *_):
        self.quit.set()
        self.thread.join(15)

    def result(self):
        return {"card_mib": max(self.mib or [0]), "watt": sum(self.watt) / max(1, len(self.watt)),
                "hot": max(self.hot or [0]), "mhz": min(self.mhz or [0]), "limit": min(self.limit or [0])}


def strata(args, sizes, family="unsloth", weights=None, tag="strata", exam=False, more=(), wait=1200):
    """more: further options of its launch; wait: seconds until it must answer, a download included. weights: Strata's name of them; None: the ones its owner uses"""
    exe = args.strata or shutil.which("strata") or os.path.expanduser("~/.local/bin/strata")
    if not os.path.exists(exe):
        print("SKIP   strata is not in the PATH: give it with STRATA_BIN=<path>")
        return None
    mark = os.path.join(args.logs, "strata-started")
    log = open(os.path.join(args.logs, "compare-%s.log" % tag), "w")
    stop = [exe, "launch", "--stop", "--data-dir", args.strata_data]
    cmd = [exe, "launch", "--access", "lan", "--no-api-key", "--family", family, "--model", weights or args.strata_model, "--yes", "--no-tui", "--data-dir", args.strata_data, *more]
    print("\n== Strata, %s\n$ %s" % (weights or args.strata_model, " ".join(cmd)), flush=True)
    with open(mark, "w") as f:
        f.write(" ".join(stop) + "\n")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    Guard.stop = lambda: (subprocess.Popen(stop, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT), p.terminate())
    try:
        # the command may stay or may leave a server behind and end with 0
        model, s = up(args.strata_url, wait, lambda: p.poll() in (None, 0) and not Guard.why)
        if not model:
            print("FAIL   Strata did not answer at %s within %.0f s, see compare-%s.log" % (args.strata_url, s, tag))
            return {"errors": ["did not start"]}
        print("up after %.0f s, model %s" % (s, model), flush=True)
        with Watch() as w:
            out = measure(Run(args.strata_url, model), sizes, args.patience, exam_for(args, tag, exam))
        out.update(w.result(), start_s=s, model=model)
        return out
    finally:
        code = subprocess.run(stop, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=300).returncode
        if code == 0:
            os.unlink(mark)
        print("Strata stopped" if code == 0 else "FAIL   the stop command ended with %d" % code, flush=True)
        log.close()


def spec(url):
    """how many drafts vLLM kept: (tokens kept, rounds)"""
    v = {}
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
            for line in r.read().decode("utf-8", "replace").splitlines():
                m = re.match(r"vllm:spec_decode_num_(accepted_tokens|drafts)_total(?:\{[^}]*\})? ([0-9.e+]+)", line)
                if m:
                    v[m[1]] = v.get(m[1], 0) + float(m[2])
    except (OSError, ValueError):
        pass
    return v.get("accepted_tokens", 0), v.get("drafts", 0)


def llama_flash(args, sizes, tag, more, drafts, exam=False):
    """Flash-Next on llama.cpp: it does not fit on the card, `more` says how its experts are shared out. One pool of context for the slots."""
    cmd = [args.llama, "--host", "127.0.0.1", "--port", str(args.port + 2), "-m", args.gguf_flash, "-fa", "on", "-np", "4", "-kvu", "-c", str(max(sizes) + 16384)] + more
    if args.gguf_table:
        cmd += ["--shard", args.gguf_table]
    if drafts:
        cmd += (["-md", args.gguf_mtp] if args.gguf_mtp else []) + ["--spec-type", "draft-mtp,ngram-mod", "--spec-draft-n-max", "3"]
    # Its fit leaves 1 GiB of the card free. The experts' cache and the drafts took more than that at work (measured 31 Dec 2026: out of
    # memory at the first requests; with 3 GiB left free, after 50 minutes of HumanEval+), so they start with more, and any that runs out is
    # started again with still more.
    r = None
    for room in (6144, 10240) if exam else (3072, 6144, 10240) if drafts or "--moe-cache-fit" in more else (1024, 3072, 6144):
        r = llama(args, sizes, "%s-%d" % (tag, room), None, exam, cmd + ["--fit-target", str(room)])
        if not any("refused" in e or "no text came" in e or e == "did not start" for e in r["errors"]) or not wait_free(120):
            break
        print("it ended at work or did not start with %d MiB left free on the card" % room, flush=True)
    else:
        r["errors"] = ["did not start"]      # none of them held: first_that_starts goes on to the next way
    r["room_mib"] = room
    return r


def exam_for(args, tag, wanted):
    """where the answers to HumanEval+ go, when this server sits the exam"""
    return (os.path.join(args.logs, "humaneval-%s.jsonl" % tag), args.humaneval) if wanted and args.humaneval else None


def vllm(args, sizes, tag, model_dir, extra, parser, exam=False):
    """One start of vLLM. Everything it writes stays under toolchain/vllm; it sends no usage report and fetches nothing."""
    home, port = args.vllm, args.port + 1
    cmd = [os.path.join(home, "venv/bin/vllm"), "serve", model_dir, "--host", "127.0.0.1", "--port", str(port), "--trust-remote-code",
           "--served-model-name", tag, "--max-model-len", str(max(sizes) + 8192), "--max-num-seqs", "4", "--gpu-memory-utilization", "0.92",
           "--enable-prefix-caching", "--language-model-only", "--reasoning-parser", parser] + extra
    cache, cuda, gcc = os.path.join(home, "cache-run"), args.cuda, args.gcc
    env = dict(os.environ, HOME=os.path.join(home, "home"), XDG_CACHE_HOME=cache, XDG_CONFIG_HOME=os.path.join(home, "home/.config"),
               TRITON_CACHE_DIR=os.path.join(cache, "triton"), FLASHINFER_WORKSPACE_BASE=cache, VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_ENGINE_READY_TIMEOUT_S="3600")
    path = [os.path.join(home, "venv/bin")]
    if cuda and os.path.exists(os.path.join(cuda, "bin/nvcc")):
        env["CUDA_HOME"] = cuda
        path.append(os.path.join(cuda, "bin"))
    gxx = os.path.join(gcc or "", "bin/x86_64-conda-linux-gnu-g++")
    if gcc and os.path.exists(gxx):
        env.update(CXX=gxx, CC=gxx[:-3] + "gcc", NVCC_PREPEND_FLAGS="-ccbin " + gxx)
        # what FlashInfer compiles with GCC 14 needs its C++ library at run time; Debian 12's is older (GLIBCXX_3.4.30)
        libs = [os.path.join(gcc, "lib", n) for n in ("libstdc++.so.6", "libgcc_s.so.1")]
        if all(os.path.exists(x) for x in libs):
            env["LD_PRELOAD"] = ":".join(libs)
    env["PATH"] = ":".join(path + [env.get("PATH", "")])
    for k in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
        env.pop(k, None)
    os.makedirs(cache, exist_ok=True)
    print("\n== %s\n$ %s" % (tag, " ".join(cmd)), flush=True)
    log_path, mark = os.path.join(args.logs, "compare-%s.log" % tag), os.path.join(args.logs, "vllm-started")
    with open(log_path, "w") as log:
        t0 = time.time()
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        with open(mark, "w") as f:
            f.write("%d\n" % p.pid)       # its process group: cmp170hx.sh ends it when this program is killed
        Guard.stop = lambda: group(p.pid, signal.SIGKILL)
        try:
            url = "http://127.0.0.1:%d" % port
            model, s = up(url, 2400, lambda: p.poll() is None)
            if not model:
                print("FAIL   %s did not come up within %.0f s; from its log:" % (tag, s))
                with open(log_path, errors="replace") as f:
                    lines = f.read().splitlines()
                said = [x for x in lines if re.search(r"Error|error:|out of memory", x)]
                print("\n".join("    " + x[-300:] for x in (said or lines)[-8:]), flush=True)
                return {"errors": ["did not start"]}
            print("up after %.0f s" % s, flush=True)
            with Watch() as w:
                out = measure(Run(url, model), sizes, args.patience, exam_for(args, tag, exam))
            kept, rounds = spec(url)
            if rounds:
                out["per_round"] = 1 + kept / rounds
                print("  drafts: %.2f tokens per round" % out["per_round"], flush=True)
            out.update(w.result(), start_s=s, model=model)
            return out
        finally:
            group(p.pid, signal.SIGTERM)
            try:
                p.wait(90)
            except subprocess.TimeoutExpired:
                pass
            group(p.pid, signal.SIGKILL)         # also what it left behind
            p.wait()
            os.unlink(mark)


def group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def vllm_flash(args, sizes):
    """Flash-Next does not fit: vLLM keeps the n-gram table in the RAM by itself, and as many experts as it must, read over PCIe."""
    total = (stress.num((stress.smi(["memory.total"]) or ["0"])[0]) or 0) / 1024
    off = max(0, math.ceil(81 - 0.92 * total))      # 73 GiB of weights, 8 for the cache, the graphs and the buffers
    with open("/proc/meminfo") as f:
        free = int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 2 ** 20
    if free < 48 + off + 10:
        print("\nSKIP   vLLM, Flash-Next: needs about %d GiB of free RAM, there are %.0f" % (48 + off + 10, free))
        return None
    extra = ["--cpu-offload-gb", str(off), "--cpu-offload-params", "w13_weight", "w2_weight"] if off else []
    print("\nvLLM, Flash-Next: %d GiB of the experts in the RAM" % off, flush=True)
    return vllm(args, sizes, "vllm-flash", os.path.join(args.models, "qwen3.8-flash-next-nvfp4"), extra, "qwen3")


def llama(args, sizes, tag, drafts, exam=False, cmd=None):
    """One start of llama.cpp's server on the GGUF made from the same checkpoint."""
    port = args.port + 2
    cmd = cmd or [args.llama, "--host", "127.0.0.1", "--port", str(port), "-m", args.gguf, "-ngl", "99", "-fa", "on", "-np", "4",
           "-c", str(4 * (max(sizes) + 8192)), "-b", "8192", "-ub", "2048"]
    if drafts:
        cmd += ["-md", args.gguf_draft, "-ngld", "99", "--spec-type", drafts, "--spec-draft-n-max", "7"]
    print("\n== %s\n$ %s" % (tag, " ".join(cmd)), flush=True)
    path = os.path.join(args.logs, "compare-%s.log" % tag)
    with open(path, "w") as log:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        Guard.stop = p.kill
        try:
            url = "http://127.0.0.1:%d" % port
            model, s = up(url, 1200, lambda: p.poll() is None, "/health")
            if not model:
                print("FAIL   %s did not come up within %.0f s, see compare-%s.log" % (tag, s, tag), flush=True)
                return {"errors": ["did not start"]}
            print("up after %.0f s" % s, flush=True)
            with Watch() as w:
                out = measure(Run(url, model), sizes, args.patience, exam_for(args, tag, exam))
            out.update(w.result(), start_s=s, model=model)
            return out
        finally:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def give_ollama(call, home, name, first, more):
    """Our own GGUF under a name in Ollama without a copy: hard links named by their checksum in its folder of blobs. first: the only
    file, or the first of several; more: what its library says beside the weights (renderer, parser, parameters)."""
    m = re.match(r"(.*)-00001-of-(\d+)\.gguf$", first)
    parts = ["%s-%05d-of-%s.gguf" % (m[1], i + 1, m[2]) for i in range(int(m[2]))] if m else [first]
    blobs, files = os.path.join(home, "models", "blobs"), {}
    os.makedirs(blobs, exist_ok=True)
    print("own weights: %s, %d file(s), %.1f GB; reading their checksums" % (first, len(parts), sum(os.path.getsize(p) for p in parts) / 1e9), flush=True)
    for p in parts:
        p, h = os.path.realpath(p), hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                x = f.read(1 << 24)
                if not x:
                    break
                h.update(x)
        blob = os.path.join(blobs, "sha256-" + h.hexdigest())
        if not os.path.exists(blob):
            try:
                os.link(p, blob)
            except OSError:      # another disk, or another owner's file
                os.symlink(p, blob)
        files["model%s.gguf" % ("-%05d-of-%05d" % (len(files) + 1, len(parts)) if m else "")] = "sha256:" + h.hexdigest()
    with call("/api/create", dict(more, model=name, files=files, stream=True), timeout=1900) as r:
        for line in r:
            e = json.loads(line)
            if e.get("error"):
                raise ValueError(e["error"])


def ollama(args, sizes, tag, name, exam=False, own=None, more=None):
    """One start of Ollama, a server of its own beside the installed service: another port, its models in <models>/ollama. The model is
    the one its library offers under this name (Q4_K_M: not the NVFP4 weights of the others), fetched at the first run."""
    port, home = args.port + 3, os.path.join(args.models, "ollama")
    url = "http://127.0.0.1:%d" % port
    os.makedirs(os.path.join(home, "home"), exist_ok=True)
    env = dict(os.environ, HOME=os.path.join(home, "home"), OLLAMA_HOST="127.0.0.1:%d" % port, OLLAMA_MODELS=os.path.join(home, "models"),
               OLLAMA_CONTEXT_LENGTH=str(max(sizes) + 8192), OLLAMA_NUM_PARALLEL="4", OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_KEEP_ALIVE="-1",
               OLLAMA_FLASH_ATTENTION="1", OLLAMA_LOAD_TIMEOUT="30m", OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1")

    def call(path, body=None, timeout=30):
        return urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"}), timeout=timeout)

    print("\n== %s: %s" % (tag, name), flush=True)
    path = os.path.join(args.logs, "compare-%s.log" % tag)
    with open(path, "w") as log:
        p = subprocess.Popen([args.ollama, "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        Guard.stop = lambda: group(p.pid, signal.SIGKILL)
        try:
            version, t0 = None, time.time()
            while not version and time.time() - t0 < 60 and p.poll() is None:
                try:
                    with call("/api/version", timeout=3) as r:
                        version = json.load(r)["version"]
                except (OSError, ValueError, KeyError):
                    time.sleep(1)
            if not version:
                print("FAIL   Ollama did not come up, see compare-%s.log" % tag, flush=True)
                return {"errors": ["did not start"]}
            print("Ollama %s" % version, flush=True)
            try:
                with call("/api/tags") as r:
                    there = name in [m.get("name") for m in json.load(r).get("models") or []]
                if own:
                    give_ollama(call, home, name, own, more or {})
                elif not there:
                    print("fetching %s from Ollama's library (an interrupted download goes on at the next run)" % name, flush=True)
                    said = -10
                    with call("/api/pull", {"model": name}, timeout=900) as r:
                        for line in r:
                            e = json.loads(line)
                            if e.get("error"):
                                raise ValueError(e["error"])
                            total, done = e.get("total") or 0, e.get("completed") or 0
                            if total > 1e9 and (100 * done // total >= said + 10 or 100 * done // total < said):
                                said = 100 * done // total
                                print("  %3d %% of %.1f GB" % (said, total / 1e9), flush=True)
                t0 = time.time()
                call("/api/generate", {"model": name, "keep_alive": -1, "stream": False}, timeout=1900).close()
                s = time.time() - t0
                with call("/api/ps") as r:
                    m = (json.load(r).get("models") or [{}])[0]
            except urllib.error.HTTPError as e:
                print("FAIL   Ollama: %s" % e.read()[:400].decode("utf-8", "replace"), flush=True)
                return {"errors": ["the model was not loaded"]}
            except (OSError, ValueError) as e:
                print("FAIL   Ollama: %s" % e, flush=True)
                return {"errors": ["the model was not loaded"]}
            share = 100 * (m.get("size_vram") or 0) / (m.get("size") or 1)
            print("up after %.0f s; %.1f GB, %.0f %% of it on the card, context %s" % (s, (m.get("size") or 0) / 1e9, share, m.get("context_length")), flush=True)
            with Watch() as w:
                out = measure(Run(url, name), sizes, args.patience, exam_for(args, tag, exam))
            out.update(w.result(), start_s=s, model=name, version=version, card_share=share)
            return out
        finally:
            group(p.pid, signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                pass
            group(p.pid, signal.SIGKILL)      # also the model's own process
            p.wait()


def nibbler(args, sizes, binary, tag, env=None, exam=False):
    """env: the switches of this start: NIBBLER_STAGE=1 (no saving beside the checkpoint's own), NIBBLER_DRAFTS=off|dflash"""
    for k in ("NIBBLER_STAGE", "NIBBLER_STAGE2", "NIBBLER_DRAFTS", "NIBBLER_KV8", "NIBBLER_CPU_EXPERTS", "NIBBLER_CPU_PCIE", "NIBBLER_CARD_RESERVE",
              "NIBBLER_EXPERT_MOVES", "NIBBLER_PROMPT_CHUNK", "NIBBLER_MTP", "NIBBLER_STAGE_TIMES", "NIBBLER_ROUND_LOG", "NIBBLER_COPY_ROWS", "NIBBLER_HUGE_PAGES", "NIBBLER_FLASH_DRAFTER", "NIBBLER_DRAFT16", "NIBBLER_COPY_WIDE", "NIBBLER_DRAFT_HEAD4", "NIBBLER_COPY_WATCH", "NIBBLER_MTP_MANY", "NIBBLER_LEND", "NIBBLER_SMALL_KV", "NIBBLER_PROD_TUNE", "NIBBLER_HC_SUB", "NIBBLER_GDN_PARTS", "NIBBLER_EXPERT_LEAST", "NIBBLER_EXPERT_PRE", "NIBBLER_EXP_TILE"):
        os.environ.pop(k, None)
    env = dict(env or {})
    args.more = env.pop("ARGS", "").split()      # not variables: more arguments of the server, and its context
    args.want_ctx = int(env.pop("CTX", 0))
    os.environ.update(env)
    try:
        return nibbler_once(args, sizes, binary, tag, exam)
    finally:
        for k in env:
            os.environ.pop(k, None)


def nibbler_once(args, sizes, binary, tag, exam):
    print("\n== Nibbler, %s" % tag, flush=True)
    args.bin, args.ctx, args.slots, args.model_dir = binary, args.want_ctx or max(max(sizes) + 8192, 20480), 4, None
    with open(os.path.join(args.logs, "compare-nibbler-%s.log" % tag), "w") as log:
        t0 = time.time()
        server = stress.start_server(args, log)
        if not server:
            print("FAIL   Nibbler did not come up, see compare-nibbler-%s.log" % tag)
            return {"errors": ["did not start"]}
        s = time.time() - t0
        Guard.stop = server.kill
        try:
            url = "http://127.0.0.1:%d" % args.port
            model, _ = up(url, 30, lambda: server.poll() is None)
            with Watch() as w:
                out = measure(Run(url, model or ""), sizes, args.patience, exam_for(args, "nibbler-" + tag, exam))
            out.update(w.result(), start_s=s, model=model)
            return out
        finally:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-flash", help="nibbler built for Flash-Next"); ap.add_argument("--bin-qwen4", help="nibbler built for Qwen4")
    ap.add_argument("--models", required=True); ap.add_argument("--vllm", help="toolchain/vllm (tools/get-vllm.sh)")
    ap.add_argument("--llama", help="llama-server"); ap.add_argument("--gguf"); ap.add_argument("--gguf-draft")
    ap.add_argument("--humaneval", help="HumanEvalPlus.jsonl.gz: the main servers also write its 164 tasks")
    ap.add_argument("--texts", help="e.g. code,edit: only the speed of writing these")
    ap.add_argument("--known", help="tools/compare-known.json: these servers are not started again")
    ap.add_argument("--cuda"); ap.add_argument("--gcc"); ap.add_argument("--only", type=str.lower, choices=["qwen4", "flash"])
    ap.add_argument("--logs", required=True); ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--final", action="store_true", help="the exam and accuracy.py's tasks for both models, and a row with a context of 200K")
    ap.add_argument("--card-steps", help="GiB of experts on the card, e.g. 42.6,39.6: Flash-Next's writing with less room, what a GiB is worth")
    ap.add_argument("--strata", default=os.environ.get("STRATA_BIN")); ap.add_argument("--strata-url", default="http://127.0.0.1:8080")
    ap.add_argument("--why", action="store_true", help="only: where the time of Qwen4 goes without drafts, reading and writing")
    ap.add_argument("--reading", action="store_true", help="only: both models reading, the kernels of prompt chunks before and after, stage by stage")
    ap.add_argument("--ollama", help="the ollama program: only Ollama is measured, with the models of its own library")
    ap.add_argument("--rest", action="store_true", help="only: what llama.cpp and Ollama were not asked yet: Flash-Next on llama.cpp, accuracy.py's tasks for Qwen4 there, and both models on Ollama from the same GGUF files")
    ap.add_argument("--gguf-ollama", help="the GGUF of Qwen4 as Ollama takes it (tools/gguf_f16.py)"); ap.add_argument("--gguf-flash", help="first file of a GGUF of Flash-Next"); ap.add_argument("--gguf-table", help="its n-gram table, when that is a file of its own"); ap.add_argument("--gguf-mtp", help="its MTP drafter, if that is a file of its own")
    ap.add_argument("--strata-data", default="/mnt/1tbm2ssd/strata"); ap.add_argument("--strata-model", default="UD-Q5_K_XL")
    ap.add_argument("--strata-nvfp4", default=os.environ.get("STRATA_NVFP4"), help="also Strata on these NVFP4 weights: NVFP4-NVIDIA")
    ap.add_argument("--sizes", default="2000,8000,32000,64000"); ap.add_argument("--patience", type=int, default=240)
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    ONLY.extend(x for x in (args.texts or "").split(",") if x)
    if args.final:
        FINAL.append(True)
    if set(ONLY) - {k for k, _ in PROMPTS}:
        ap.error("--texts: " + ", ".join(k for k, _ in PROMPTS))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the servers are stopped too
    os.makedirs(args.logs, exist_ok=True)
    if used() > 1500:
        print("FAIL   %.0f MiB of the card are in use: stop the other server first" % used())
        return 1
    flash_there = os.path.exists(os.path.join(args.models, "qwen3.8-flash-next-nvfp4/config.json"))
    plan = []
    if args.only != "flash":
        dirs = [os.path.join(args.vllm, "models/qwen4-nvfp4-%d" % n) for n in (11, 4)] if args.vllm else []
        there = [d for d in dirs if os.path.exists(os.path.join(d, "config.json"))]
        rows, short = [], [z for z in sizes if z <= 8000][-1:] or sizes[:1]      # the starts that only explain read one text
        if args.llama and args.gguf:
            rows.append(("llama plain", lambda: llama(args, short, "llama-plain", None)))
            if args.gguf_draft:
                rows.append(("llama drafts", lambda: first_that_starts(lambda: llama(args, sizes, "llama-drafts", "draft-dflash2,ngram-mod", True),
                                                                       lambda: llama(args, sizes, "llama-dflash2", "draft-dflash2", True))))
        if there:
            src = os.path.join(args.models, "qwen4-nvfp4")        # the one whose weights are there now
            d = next((d for d in there if os.path.exists(os.path.join(src, "model-00001-of-000%s.safetensors" % d[-2:].replace("-", "0")))), there[0])
            mtp = {"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True}
            df = {"method": "dflash", "model": os.path.join(args.vllm, "models/dflash2"), "num_speculative_tokens": 7}
            rows.append(("vLLM plain", lambda: vllm(args, short, "vllm-qwen4-plain", d, [], "qwen4")))
            rows.append(("vLLM MTP", lambda: vllm(args, sizes, "vllm-qwen4-mtp", d, ["--speculative-config", json.dumps(mtp)], "qwen4")))
            if os.path.exists(os.path.join(df["model"], "config.json")):
                rows.append(("vLLM DFlash2", lambda: vllm(args, sizes, "vllm-qwen4-dflash2", d, ["--speculative-config", json.dumps(df)], "qwen4", True)))
        if args.bin_qwen4:
            # the savings are named, not taken from the build's default (the CMP 170HX build serves without them)
            n = lambda sz, tag, env, exam=False: lambda: nibbler(args, sz, args.bin_qwen4, tag, env, exam)
            sv = {"NIBBLER_STAGE2": "gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8,dense_w4"}
            rows += [("N bf16 plain", n(short, "bf16-plain", {"NIBBLER_STAGE": "1", "NIBBLER_DRAFTS": "off"})),
                     ("N saved plain", n(short, "saved-plain", dict(sv, NIBBLER_DRAFTS="off"))),
                     ("N saved", n(sizes, "saved", sv, True)),
                     ("N dflash", n(short, "dflash", {"NIBBLER_STAGE": "1", "NIBBLER_DRAFTS": "dflash"})),
                     ("Nibbler", n(sizes, "qwen4", {"NIBBLER_STAGE": "1", "NIBBLER_ROUND_LOG": "1"}, args.final or not args.known))]
            if args.final:      # as tools/server.sh starts it with 200k
                rows += [("N 200K", n(LONG, "qwen4-200k", {"NIBBLER_STAGE": "1", "CTX": "204800"}))]
            if ONLY:     # the short check (cmp170hx.sh qwen4-quick): the server as it is, its round by stages, long copy rounds
                rows = [r for r in rows if not r[0].startswith("N ") or r[0] in ("N saved plain", "N saved")]
                rows += [("N no wide", n(short, "qwen4-narrow", {"NIBBLER_STAGE": "1", "NIBBLER_ROUND_LOG": "1", "ARGS": "--copy-wide 0"}))]
        if args.why:      # one change per row; without drafts, as vLLM in tools/vllm_profile.py
            w = {"NIBBLER_STAGE": "1", "NIBBLER_DRAFTS": "off"}
            sizes = [8000, 32000]
            rows = [("N plain", n(sizes, "why-plain", w)),
                    ("N chunk 4096", n(sizes, "why-4096", dict(w, ARGS="--prompt-chunk 4096"))),
                    ("N chunk 16384", n(sizes, "why-16384", dict(w, ARGS="--prompt-chunk 16384"))),
                    ("N stages", n(sizes, "why-stages", dict(w, NIBBLER_STAGE_TIMES="1")))]
        if args.reading:      # the same bits in every row: only the times may differ
            w = {"NIBBLER_STAGE": "1", "NIBBLER_DRAFTS": "off"}
            sizes = [8000, 32000]
            rows = [("Nibbler", n(sizes, "read-now", w))]
            t = os.environ.get("TRY_QWEN4_TILE") or "3"      # the experts' kernel in the shape its test found fastest (tools/cmp170hx.sh reading)
            if t != "3":
                rows.append(("N shape " + t, n(sizes, "read-shape", dict(w, NIBBLER_EXP_TILE=t))))
            rows.append(("N drafts", n(sizes, "read-drafts", {"NIBBLER_STAGE": "1"})))      # as the server is used, and as vLLM was measured
        plan.append(("Qwen4-35B-A3B", rows))
    if args.only != "qwen4":
        rows = [("Strata", lambda: strata(args, sizes))]
        if args.strata_nvfp4:       # the same NVFP4 weights as vLLM's and Nibbler's: this row compares the engines alone
            rows.append(("Strata NVFP4", lambda: strata(args, sizes, "nvfp4", args.strata_nvfp4, "strata-nvfp4", True)))
        if args.vllm and flash_there:
            rows.append(("vLLM", lambda: vllm_flash(args, sizes)))
        if args.bin_flash and flash_there:
            one = [z for z in sizes if z <= 8000][-1:] or sizes[:1]      # long texts only where a switch may change how they are read
            rows.append(("Nibbler", lambda: nibbler(args, sizes if args.final else sorted({sizes[0], sizes[-1]}), args.bin_flash, "flash", {"NIBBLER_EXPERT_LOG": "1", "NIBBLER_ROUND_LOG": "1"}, True)))
            if args.final or args.strata_nvfp4:      # the saved counts come from earlier runs of these very texts: here the server starts without them
                rows.append(("N no counts", lambda: nibbler(args, one, args.bin_flash, "flash-no-counts", {"NIBBLER_EXPERT_LOG": "1", "NIBBLER_ROUND_LOG": "1", "NIBBLER_EXPERT_COUNTS": "0"})))
            if args.final:      # as tools/server.sh starts it with 200k
                rows.append(("N 200K", lambda: nibbler(args, LONG, args.bin_flash, "flash-200k", {"NIBBLER_EXPERT_LOG": "1", "CTX": "204800", "ARGS": "--kv-gib 5.6 --host-cache-gib 8"})))
            # one saving at a time against the row before them, then together (docs/cmp170hx.md); COMPARE_LOSSY=1: also those that take
            # bits from weights or KV cells - not wanted now (23 Dec 2026: speed is not to cost quality). Measured on 23 Dec 2026 and left out: 32K chunks alone (reading +17 %, writing -11 to -28 %), moves of 64 pairs every 2 rounds (no gain),
            # copies in rounds of 16 rows, not 32 (edits 227 against 226-236: no gain), MTP drafts, which DFlash 2 replaced (NIBBLER_FLASH_DRAFTER=mtp: code 145 against 164), DFlash 2 in 16 bits (accepts no more drafts than in NVFP4, rounds 1.5 ms longer: 161 against 166 on code),
            # 160 or 256 pairs of experts per round of moves, not 96 (166/239 and 165/235 against 172/235: no gain),
            # a fifth of the CPU's experts over PCIe (no gain), KV in 8 bits alone (writing +2 to +18 %)
            for name, tag, z, exam, env in [] + ([
                                      ("N dense8", "dense8", one, False, {"NIBBLER_STAGE2": "gdn,attn"}),
                                      ("N all+8bit", "all", one if ONLY else sizes, True, {"NIBBLER_STAGE2": "gdn,attn,kv8"})] if os.environ.get("COMPARE_LOSSY") == "1" else []):
                rows.append((name, lambda tag=tag, z=z, env=env, exam=exam: nibbler(args, z, args.bin_flash, "flash-" + tag, dict(env, NIBBLER_EXPERT_LOG="1", NIBBLER_ROUND_LOG="1"), exam)))
            for g in (args.card_steps or "").split(",") if args.card_steps else []:
                rows.append(("N %s GiB" % g, lambda g=g: nibbler(args, sizes[:1], args.bin_flash, "flash-%sg" % g, {"NIBBLER_EXPERTS_CARD": g, "NIBBLER_EXPERT_LOG": "1"})))
        if args.reading:
            sizes = [8000, 32000]
            f = lambda tag, env: lambda: nibbler(args, sizes, args.bin_flash, tag, dict(env, NIBBLER_EXPERT_LOG="1", NIBBLER_ROUND_LOG="1"))
            sizes = [2000, 8000, 64000]
            rows = [("Nibbler", f("read-flash-now", {}))]
            t = os.environ.get("TRY_FLASH_TILE") or "3"
            if t != "3":
                rows.append(("N shape " + t, f("read-flash-shape", {"NIBBLER_EXP_TILE": t})))
        plan.append(("Qwen3.8-Flash-Next", rows))
    sampling = {"min_p": 0, "presence_penalty": 0, "repeat_penalty": 1, "temperature": 1, "top_k": 20, "top_p": 0.95}      # both as in Ollama's library
    own4 = {"renderer": "qwen4", "parser": "qwen4", "parameters": dict(sampling, draft_num_predict=4)}
    own_flash = {"renderer": "qwen3.8", "parser": "qwen3.5", "parameters": sampling}
    if args.ollama and not args.rest:
        slow = os.environ.get("OLLAMA_EXAM") == "1"      # Flash-Next does not fit on the card: HumanEval+ may take hours there
        plan = [(title, [("Ollama", lambda tag=tag, name=name, exam=exam: ollama(args, sizes, tag, name, exam))]) for key, title, tag, name, exam in (
            ("qwen4", "Qwen4-35B-A3B", "ollama-qwen4", "qwen4:35b-a3b-q4_K_M", True),
            ("flash", "Qwen3.8-Flash-Next", "ollama-flash", "qwen3.8-flash-next:125b-a6b-q4_K_M", slow)) if args.only in (None, key)]
    if args.rest:
        def with_tasks(how, f):
            TASKS[:] = [how]
            try:
                return f()
            finally:
                TASKS[:] = []
        slow = os.environ.get("LLAMA_EXAM") == "1"      # HumanEval+ may take hours there
        what, q, f = os.environ.get("REST_WHAT") or "", [], []
        if args.llama and args.gguf and not what:
            q.append(("llama tasks", lambda: with_tasks("only", lambda: llama(args, [8000], "llama-tasks", "draft-dflash2,ngram-mod" if args.gguf_draft else None))))
        if args.ollama and args.gguf_ollama and what in ("", "ollama"):
            q.append(("Ollama", lambda: with_tasks("with", lambda: ollama(args, sizes, "ollama-qwen4", "own-qwen4:latest", True, args.gguf_ollama, own4))))
        if args.llama and args.gguf_flash and what in ("", "flash"):
            # The most used experts on the card, and a share of the missing ones computed by the CPU instead of copied over PCIe. llama.cpp
            # leaves that share at 0 and says it was not measured (docs/moe-cache.md). 31 Dec 2026: 0 was the fastest for one request, 50-95 % for
            # four at once; drafts and layers in the RAM for good were slower.
            ways = {"cpu%d" % n: ["--moe-cache-fit"] + (["--moe-cache-cpu-share", "%.2f" % (n / 100)] if n else []) for n in (0, 50, 85, 95)}
            seen, short = {}, [2000]
            def pace(r):      # code and edits, one after the other
                v = [((r or {}).get(k) or {}).get("tok_s", 0) for k in ("code", "edit")]
                return 2 / sum(1 / x for x in v) if all(v) else 0.0
            def fastest():
                return max(ways, key=lambda k: pace(seen.get(k)))
            def way(w):
                seen[w] = llama_flash(args, short, "llama-flash-" + w, ways[w], False)
                return seen[w]
            def mtp():
                seen["mtp"] = llama_flash(args, short, "llama-flash-mtp", ways[fastest()], True)
                return seen["mtp"]
            def best():      # the fastest share, with drafts only when they were faster; without them when they do not start
                w = fastest()
                d = pace(seen.get("mtp")) > pace(seen.get(w))
                print("fastest: %s, %s" % (w, "with drafts" if d else "without drafts"), flush=True)
                return with_tasks("with", lambda: first_that_starts(*[lambda d=d: llama_flash(args, sizes, "llama-flash-best-%s" % ("mtp" if d else "plain"), ways[w], d, slow) for d in ((True, False) if d else (False,))]))
            f = [("llama " + w, lambda w=w: way(w)) for w in ways] + [("llama mtp", mtp), ("llama best", best)]
        if args.ollama and args.gguf_flash and not args.gguf_table and what in ("", "ollama"):
            f.append(("Ollama", lambda: with_tasks("with", lambda: ollama(args, sizes, "ollama-flash", "own-flash-next:latest", slow, args.gguf_flash, own_flash))))
        if what == "strata":      # both models on the Strata that is installed now, and the short tasks on vLLM
            dirs = [os.path.join(args.vllm, "models/qwen4-nvfp4-%d" % n) for n in (11, 4)] if args.vllm else []
            src = os.path.join(args.models, "qwen4-nvfp4")
            d = next((d for d in dirs if os.path.exists(os.path.join(d, "config.json"))
                      and os.path.exists(os.path.join(src, "model-00001-of-000%s.safetensors" % d[-2:].replace("-", "0")))), None)
            if d:
                df = {"method": "dflash", "model": os.path.join(args.vllm, "models/dflash2"), "num_speculative_tokens": 7}
                q.append(("vLLM tasks", lambda: with_tasks("only", lambda: vllm(args, [8000], "vllm-tasks", d, ["--speculative-config", json.dumps(df)], "qwen4"))))
            else:
                print("SKIP   vLLM or its copy of Qwen4 is not here", flush=True)
            w4 = os.environ.get("STRATA_QWEN4") or "Ultra"      # Strata has no NVFP4 of Qwen4: its own largest build
            s4 = lambda tag, more: lambda: strata(args, sizes, "qwen4-35b-a3b", w4, tag, True, more, 4 * 3600)
            q.append(("Strata", lambda: with_tasks("with", lambda: first_that_starts(s4("strata-qwen4", ["--drafting", "dflash2"]), s4("strata-qwen4-default", [])))))
            f.append(("Strata", lambda: with_tasks("with", lambda: strata(args, sizes, "nvfp4", args.strata_nvfp4 or "NVFP4-NVIDIA", "strata-nvfp4", True))))
        plan = [(t, x) for key, t, x in (("qwen4", "Qwen4-35B-A3B", q), ("flash", "Qwen3.8-Flash-Next", f)) if x and args.only in (None, key)]
    known, since = {}, ""
    if args.known and os.path.exists(args.known):
        with open(args.known) as f:
            k = json.load(f)
        known, since = k["results"], k["from"]
    everything = {}
    for title, rows in plan:
        got = everything[title] = {}
        if args.final:      # servers that are not installed here, but were measured before, belong into the table too
            rows = [(n, None) for n in known.get(title, {}) if n not in [r[0] for r in rows]] + rows
        for name, f in rows:
            if name in known.get(title, {}):     # measured before, the same each time: not started again
                got[name + "*"] = known[title][name]
                print("\n== %s: from %s (*)" % (name, since), flush=True)
                continue
            if not wait_free(120):
                print("FAIL   the card did not become free: %s was not measured" % name)
                got[name] = {"errors": ["the card was not free"]}
                continue
            # Flash-Next on Nibbler locks about 83 GiB of the RAM: only when the server before it has given its own back
            if title.startswith("Qwen3.8") and (name.startswith("N ") or name == "Nibbler") and not wait_ram(95, 180):
                print("FAIL   %s was not started: it needs 95 GiB of free RAM, there are %.0f. Which program holds it: ps aux --sort=-rss | head" % (name, ram()[0]), flush=True)
                got[name] = {"errors": ["not enough free RAM"]}
                continue
            cool()
            with Guard(args, name):
                try:
                    r = f()
                except Exception:
                    if not Guard.why:
                        raise
                    r = None      # it was stopped in the middle of a request
            if Guard.why:
                r = dict(r or {}, errors=[Guard.why])
            if r:
                got[name] = r
            with open(os.path.join(args.logs, "compare.json"), "w") as j:
                json.dump(everything, j, indent=1)
        # each model's table as soon as it is whole
        table(title, got, sorted({*sizes, *LONG}) if args.final else sizes)
        if title.startswith("Qwen4") and not args.why and not args.reading and not args.ollama and not args.rest:
            why(got)
    runs = [r for got in everything.values() for r in got.values()]
    return 1 if not runs or any(r["errors"] for r in runs) else 0


def first_that_starts(*ways):
    r = None
    for f in ways:
        r = f()
        if r["errors"] != ["did not start"] or not wait_free(120):
            break
    return r


def why(got):
    """The speed of writing against llama.cpp, taken apart. Every step changes one thing, and the steps multiply to the whole."""
    steps = [("engine: the same weights, no drafts", "llama plain", "N bf16 plain"), ("drafts: DFlash 2", "N bf16 plain", "N dflash"),
             ("drafts: copying from the prompt too", "N dflash", "Nibbler"),
             ("all of it", "llama plain", "Nibbler"), ("", None, None),
             ("engine against vLLM, no drafts", "vLLM plain", "N bf16 plain"), ("with drafts, against llama.cpp", "llama drafts", "Nibbler"),
             ("with drafts, against vLLM MTP", "vLLM MTP", "Nibbler"), ("with drafts, against vLLM DFlash 2", "vLLM DFlash2", "Nibbler"),
             ("savings on the other weights, no drafts", "N bf16 plain", "N saved plain"),
             ("savings on the other weights, with drafts", "Nibbler", "N saved")]
    if "Nibbler" not in got:
        return
    got = dict(got, **{k[:-1]: v for k, v in got.items() if k.endswith("*")})
    print("\nRESULT WHY, times as fast (experts NVFP4 everywhere, the other weights as in the checkpoint unless \"savings\")\n%-42s" % "" + "".join("%10s" % k for k, _ in PROMPTS))
    for title, a, b in steps:
        cells = []
        for kind, _ in PROMPTS:
            try:
                cells.append("x %.2f" % (got[b][kind]["tok_s"] / got[a][kind]["tok_s"]))
            except (KeyError, TypeError, ZeroDivisionError):
                cells.append("-" if a else "")
        print(("%-42s" % title + "".join("%10s" % c for c in cells)).rstrip())
    print(flush=True)


def table(title, got, sizes):
    names = list(got)
    if not names:
        print("\n%s: nothing to measure" % title)
        return
    print("\nRESULT %s, one card, times taken at the client%s\n%-30s" % (title, ", * from an earlier report" if any(n.endswith("*") for n in names) else "", "") + "".join("%14s" % n for n in names))
    base = next((n for w in ("Strata NVFP4", "Strata") for n in names if n.rstrip("*") == w), None)      # the same weights first
    def row(title, f):
        cells = []
        for n in names:
            try:
                cells.append(f(got[n]))
            except (KeyError, TypeError):
                cells.append("-")
        print("%-30s" % title + "".join("%14s" % c for c in cells))
    for kind, _ in chosen():
        row(kind + ", tok/s", lambda r: "%.1f" % r[kind]["tok_s"])
        if base and kind in got[base]:      # Strata is the yardstick: how much faster (+) or slower (-) than it
            row("  against " + base.rstrip("*"), lambda r: "=" if r is got[base] else "%+.0f %%" % (100 * (r[kind]["tok_s"] / got[base][kind]["tok_s"] - 1)))
    if ONLY:
        sizes = [z for z in sizes if any(str(z) in map(str, r.get("reading") or {}) for r in got.values())]
    else:
        row("four at once, tok/s", lambda r: "%.1f" % r["four"]["tok_s"])
    got = {k: dict(v, reading={int(z): r for z, r in (v.get("reading") or {}).items()}) for k, v in got.items()}   # a file's keys are text
    for z in sizes:
        row("reading %d, tok/s" % z, lambda r: "%.0f" % r["reading"][z]["tok_s"] if "tok_s" in r["reading"][z] else "(%.0f s)" % r["reading"][z]["left_out_s"])
        row("  codes", lambda r: "right" if r["reading"][z]["right"] else "WRONG")
        row("  next question, s", lambda r: "%.2f" % r["reading"][z]["next_first_s"])
    if any("humaneval" in r for r in got.values()):
        row("HumanEval+, of 164", lambda r: "%d" % r["humaneval"]["passed"])
    if any("accuracy" in r for r in got.values()):
        for k in ("arithmetic", "edit", "facts", "records"):
            row("right: " + k, lambda r: "%d of %d" % (r["accuracy"][k]["right"], r["accuracy"][k]["of"]))
    row("17 * 23", lambda r: "right" if r["arithmetic"] else "WRONG")
    row("start, s", lambda r: "%.0f" % r["start_s"])
    row("card memory, GiB", lambda r: "%.1f" % (r["card_mib"] / 1024))
    row("card power, W", lambda r: "%.0f" % r["watt"])
    if any("hot" in r for r in got.values()):
        row("hottest, C", lambda r: "%.0f" % r["hot"])
        row("lowest clock at work, MHz", lambda r: "%.0f" % r["mhz"])
        row("lowest power limit, W", lambda r: "%.0f%s" % (r["limit"], " !" if r["limit"] < 250 else ""))      # !: slowed down for a while
    print(flush=True)


if __name__ == "__main__":
    sys.exit(main())
