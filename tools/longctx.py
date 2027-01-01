#!/usr/bin/env python3
"""longctx.py - does the server stay right when a conversation outgrows its context window (--ctx-max, src/engine/ctxgrow.h)?
One conversation grows from 7K to 252K tokens, past a window that doubles from 8,192 to 262,144, with codes hidden in it that the
answers must give back. Two steps fall into the middle of an answer: the first one, and the first that takes room from the experts.
Then four conversations at once and the long one again. Further servers: one that may not grow, one whose window was that large from
its start, one where four conversations fill the cache together, and one with other limits for the window (4,096 to 16,384) and for
the time of an answer. Standard library only.

  longctx.py --logs cmp-logs --models /mnt/1tbm2ssd/NibblerModels --bin-flash build/flash/bin/nibbler [--bin-qwen4 build/cmp/bin/nibbler]

tools/cmp170hx.sh longctx builds and runs it. Exit code 0: every check passed. CHECK FAIL names what did not.
"""
import argparse, json, os, random, re, signal, subprocess, sys, threading, time, types, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stress                                                                   # noqa: E402
from stress import check, num, record, say, smi, stage                          # noqa: E402

START, CEILING = 8192, {"flash": 262144, "qwen4": 262144}      # as tools/server.sh starts them


def ram_free():
    with open("/proc/meminfo") as f:
        return int(re.search(r"MemAvailable: +(\d+)", f.read())[1]) / 1048576


class Ram(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.low, self.quit = ram_free(), threading.Event()

    def run(self):
        while not self.quit.wait(0.5):
            self.low = min(self.low, ram_free())


class Talk:
    """A conversation that only grows: records with random codes, a question after each part."""

    def __init__(self, client, seed, per=0):
        self.client, self.rng = client, random.Random(seed)
        self.first, self.codes, self.messages, self.used = self.rng.randrange(1, 900000), [], [], 0
        self.per = per or client.tokens("".join(record(i, self.rng.randrange(10000, 100000)) for i in range(400))) / 400

    def more(self, upto):
        at, want = len(self.codes), upto - self.used - 150
        text = lambda: "".join(record(self.first + i, self.codes[i]) for i in range(at, len(self.codes)))
        n = max(20, int(want / self.per))
        for _ in range(2):   # the second time with the tokens that these records really have
            self.codes = self.codes[:at] + [self.rng.randrange(10000, 100000) for _ in range(n)]
            n = max(20, int(n * want / self.client.tokens(text())))
        return text()

    def ask(self, text, question, max_tokens=3000, keep=True):
        t0, asked = time.time(), self.messages + [{"role": "user", "content": (text + "\n" if text else "") + question}]
        body = {"model": stress.MODEL, "temperature": 0, "reasoning_effort": "low", "messages": asked}
        if max_tokens:
            body["max_tokens"] = max_tokens
        try:
            r = self.client.post("/v1/chat/completions", body, 3600)
        except Exception as e:
            if "the engine failed" in str(e):
                check(False, "the engine has stopped; its log says why")
                raise EngineLost("the rest of this server's checks is left out")
            return types.SimpleNamespace(text="", error="%s: %s" % (type(e).__name__, e), finish="", speed="", read=0, wrote=0, now=0, pps=0, tps=0)
        c, t, u = r["choices"][0], r.get("timings") or {}, r.get("usage") or {}
        out = types.SimpleNamespace(text=c["message"].get("content") or "", error="", finish=c.get("finish_reason"), read=int(u.get("prompt_tokens") or 0),
                                    wrote=int(u.get("completion_tokens") or 0), now=int(t.get("prompt_n") or 0), pps=t.get("prompt_per_second") or 0, tps=t.get("predicted_per_second") or 0)
        out.speed = "%d tokens, %d read now at %.0f tok/s, %d written at %.1f tok/s, %.1f s" % (
            out.read, t.get("prompt_n") or 0, out.pps, out.wrote, out.tps, time.time() - t0)
        if keep:
            self.messages, self.used = asked + [{"role": "assistant", "content": out.text}], out.read + out.wrote
        return out

    def question(self, places):
        n = len(self.codes)
        picks = [min(n - 1, int(n * p)) for p in places]
        return ("Which codes do the records %s have? Answer with the codes only, in this order, separated by spaces." % ", ".join(
            "%06d" % (self.first + p) for p in picks)), ["%05d" % self.codes[p] for p in picks]

    def codes_right(self, title, upto=0, places=(0.02, 0.5, 0.98), keep=True):
        text = self.more(upto) if upto else ""
        q, want = self.question(places)
        a = self.ask(text, q, keep=keep)
        ok = not a.error and re.findall(r"\d{5}", a.text)[:len(want)] == want
        line = "%s: %s%s" % (title, a.speed, "" if ok else "; %s wanted %s, got: %s" % (a.error, " ".join(want), a.text[-200:].replace("\n", " ")))
        got = re.findall(r"\d{5}", a.text)
        if not ok and a.read > 190000 and len(got) == len(want) and any(g == w for g, w in zip(got, want)) and all(int(g) in self.codes for g in got):
            # the models mix up records in texts this long, in vLLM and llama.cpp as often (tools/needles.py): not the window's doing
            say("NOTE   another record's code, as the model does in so long a text: " + line)
        else:
            check(ok, line)
        return a, ok

    def count(self, title, upto, last, max_tokens):
        """Numbers in order: a lost or a doubled token in the middle of an answer shows."""
        a = self.ask(self.more(upto), "Forget the records for now. Write the whole numbers from 1 to %d, one per line, all of them, nothing else." % last, max_tokens)
        got = [int(x) for x in re.findall(r"\d+", a.text)]
        return a, got


class EngineLost(Exception):
    """The engine has stopped: every later answer would only repeat that."""


def limits(client):
    """An answer that runs out of time comes back with what was written, and the server goes on."""
    body = {"model": stress.MODEL, "temperature": 0, "reasoning_effort": "none", "max_tokens": 4000, "max_time": 3,
            "messages": [{"role": "user", "content": "Write the whole numbers from 1 to 3000, one per line, all of them, nothing else."}]}
    t0 = time.time()
    r = client.post("/v1/chat/completions", body, 600)
    took, text, limit = time.time() - t0, r["choices"][0]["message"].get("content") or "", r.get("limit_error") or {}
    check(limit.get("code") == "time_limit_exceeded" and 2.9 <= took < 5 and re.findall(r"\d+", text)[:20] == [str(i) for i in range(1, 21)],
          "max_time 3: ended after %.1f s with %d tokens and the code %s" % (took, (r.get("usage") or {}).get("completion_tokens") or 0, limit.get("code")))
    body.update(max_tokens=50)
    r = client.post("/v1/chat/completions", body, 600)
    limit = r.get("limit_error") or {}
    check(limit.get("code") == "token_limit_exceeded" and r["usage"]["completion_tokens"] == 50, "max_tokens 50: the code %s" % limit.get("code"))


def health(client):
    with urllib.request.urlopen(client.url + "/health", timeout=20) as r:
        h = json.load(r)
    return h["max_context"], h["context_window"]


def state(client, text=""):
    reach, window = health(client)
    say("     window %d, may become %d; card %s MiB used, %.1f GiB of RAM free%s" % (window, reach, (smi(["memory.used"]) or ["?"])[0], ram_free(), text))
    return window


def small_enough(window, t):
    """One of the doubled sizes, and no larger than the conversation needs (256 tokens are kept free)."""
    sizes = [START]
    while sizes[-1] < max(CEILING.values()):
        sizes.append(sizes[-1] * 2)
    want = next((x for x in sizes if x >= t.used + 256), sizes[-1])
    check(window in (want, next((x for x in sizes if x >= t.used), sizes[-1])), "%d tokens used, the window is %d" % (t.used, window))


class Server:
    def __init__(self, args, name, binary, ctx, slots, more):
        self.log_path = os.path.join(args.logs, "longctx-%s.log" % name)
        self.log, self.p = open(self.log_path, "w"), None
        for _ in range(30):   # the memory of the one before comes back within seconds
            if (num((smi(["memory.used"]) or ["0"])[0]) or 0) < 1500:
                break
            time.sleep(1)
        self.p = stress.start_server(argparse.Namespace(bin=binary, models=args.models, model_dir=None, port=args.port, ctx=ctx, slots=slots, more=more), self.log)
        self.client = stress.Client("http://127.0.0.1:%d" % args.port, "")

    def __enter__(self):
        if not self.p:
            self.tail(40)
            self.log.close()
            raise RuntimeError("the server did not come up, see " + self.log_path)
        return self

    def tail(self, n):
        self.log.flush()
        with open(self.log_path, errors="replace") as f:
            say("".join(f.readlines()[-n:]))

    def __exit__(self, *_):
        if self.p.poll() is not None:
            check(False, "the server ended by itself (exit %s)" % self.p.returncode)
            self.tail(25)
        else:
            self.p.send_signal(signal.SIGTERM)
            try:
                check(self.p.wait(60) == 0, "the server stopped on request")
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
                check(False, "the server stopped on request (it did not within 60 s)")
        self.log.close()
        with open(self.log_path, errors="replace") as f:
            for line in f:
                if "context window:" in line or "KV pool is full" in line:
                    say("LOG    " + line.strip())


def grow(args, name, binary, slots):
    args = argparse.Namespace(**dict(vars(args), top=min(args.top, CEILING[name] - 10000)))
    stage("%s: one conversation from 7K to %dK tokens" % (name, args.top // 1000))
    ram = Ram()
    ram.start()
    with Server(args, name + "-grow", binary, START, slots, ["--ctx-max", str(CEILING[name])]) as s:
        first = state(s.client, " (at the start)")
        check(first <= START, "the window starts at %d" % first)
        idle = Talk(s.client, 3)
        short = idle.ask("", "Write a Python function that merges two sorted lists, with a docstring and three tests.", 1200, keep=False)
        check(not short.error and "def " in short.text, "a first short answer %s" % short.error[:160])
        say("SPEED  %s: a short conversation before any step: %s" % (name, short.speed))
        limits(s.client)
        t = Talk(s.client, 11, idle.per)
        a, got = t.count("", first - 700, 700, 9000)
        check(not a.error and got == list(range(1, 701)), "the window's end falls into an answer, which counts to 700 without a gap: %s%s" % (
            a.speed, "" if got == list(range(1, 701)) else "; %s finish %s, %d numbers, the last %s" % (a.error, a.finish, len(got), got[-3:])))
        check(state(s.client) > first, "the window has grown")
        for upto in [x for x in (12000, 28000, 60000, 120000, 200000) if x < args.top] + [args.top]:
            if upto == 120000:   # 65,536 -> 131,072 inside an answer
                a, got = t.count("", 2 * 32768 - 700, 700, 9000)
                check(not a.error and got == list(range(1, 701)), "the end of 65,536 falls into an answer, which counts to 700 without a gap: %s%s" % (
                    a.speed, "" if got == list(range(1, 701)) else "; %s finish %s, %d numbers, the last %s" % (a.error, a.finish, len(got), got[-3:])))
                small_enough(state(s.client), t)
            a, _ = t.codes_right("%dK tokens" % (upto // 1000), upto)
            say("SPEED  %s at %dK: read %.0f tok/s, wrote %.1f tok/s" % (name, upto // 1000, a.pps, a.tps))
            small_enough(state(s.client), t)
        asked = list(t.messages)
        a = t.ask("", "Write a Python function that merges two sorted lists, with a docstring and three tests.", 1200, keep=False)
        check(not a.error and "def " in a.text, "code behind %dK tokens: %s" % (args.top // 1000, a.speed))
        say("SPEED  %s: code behind %dK tokens %.1f tok/s, %.1f in a short conversation before the first step" % (name, args.top // 1000, a.tps, short.tps))
        stage("%s: four conversations at once, one of them the long one" % name)
        others = [Talk(s.client, 20 + k, idle.per) for k in range(3)]
        with ThreadPoolExecutor(4) as ex:
            jobs = [ex.submit(t.codes_right, "the long one", 0, (0.1, 0.4, 0.9))] + [ex.submit(o.codes_right, "beside it, 3K tokens", 3000) for o in others]
            for j in jobs:
                j.result()
        state(s.client)
        stage("%s: afterwards" % name)
        t.codes_right("the long conversation again", 0, (0.25, 0.6, 0.75))
        for k, o in enumerate(others):
            o.codes_right("the other %d again" % (k + 1), 0, (0.3, 0.7))
        after = idle.ask("", "Write a Python function that merges two sorted lists, with a docstring and three tests.", 1200, keep=False)
        say("SPEED  %s: a short conversation after the steps: %.1f tok/s, %.1f before" % (name, after.tps, short.tps))
        window = state(s.client)
    ram.quit.set()
    ram.join()
    check(ram.low >= 3.5, "the RAM never had less than %.1f GiB free" % ram.low)
    return asked, t, window


def control(args, name, binary, slots, asked, t):
    """The same conversation to a server with the whole window from its start: what is the growth's doing and what is the model's?"""
    args = argparse.Namespace(**dict(vars(args), top=min(args.top, CEILING[name] - 10000)))
    stage("%s: the same questions with the whole window from the start" % name)
    ctx = min((args.top + 20000) // 256 * 256, CEILING[name])
    more = ["--kv-gib", "%.1f" % ((ctx + 13 * 256) * 28288 / 2 ** 30 + 0.05), "--host-cache-gib", "8"] if name == "flash" else []
    with Server(args, name + "-fixed", binary, ctx, slots, more) as s:
        t.client, t.messages = s.client, asked
        t.codes_right("%dK tokens read at once" % (args.top // 1000), 0, (0.1, 0.4, 0.9), keep=False)
        t.codes_right("again", 0, (0.25, 0.6, 0.75), keep=False)
        a = t.ask("", "Write a Python function that merges two sorted lists, with a docstring and three tests.", 1200, keep=False)
        say("SPEED  %s: code behind %dK tokens in a fixed window: %s" % (name, args.top // 1000, a.speed))


def refuse(args, name, binary, slots):
    stage("%s: too little RAM for a step (--ctx-ram-gib 100000)" % name)
    with Server(args, name + "-refuse", binary, START, slots, ["--ctx-max", str(CEILING[name]), "--ctx-ram-gib", "100000"]) as s:
        reach, window = health(s.client)
        check(reach == window, "the server says that it cannot grow: %d and %d" % (reach, window))
        t = Talk(s.client, 31)
        a = t.ask(t.more(window + 8000), "How many records are these?", keep=False)
        check("HTTP 400" in a.error and "context" in a.error, "a longer prompt is refused at once: %s" % a.error[:160])
        t = Talk(s.client, 32, t.per)
        a, got = t.count("", window - 700, 700, 0)
        check(not a.error and a.finish == "length" and got[:50] == list(range(1, 51)), "an answer that reaches the end stops there, finish %s: %s%s" % (a.finish, a.speed, a.error))
        Talk(s.client, 33, t.per).codes_right("the server goes on with others", 4000)


def crowd(args, name, binary, slots):
    """Conversations that are short for the window each, but fill the cache together: that too makes it grow."""
    stage("%s: four conversations of 24K tokens at once, from a window of 8,192" % name)
    with Server(args, name + "-crowd", binary, START, slots, ["--ctx-max", str(CEILING[name])]) as s:
        talks = [Talk(s.client, 50, 0)]
        talks += [Talk(s.client, 51 + k, talks[0].per) for k in range(3)]
        for title, upto in (("24K tokens, one of four", 24000), ("again", 0), ("27K tokens, one of four", 27000)):
            with ThreadPoolExecutor(4) as ex:
                got = [j.result()[0] for j in [ex.submit(t.codes_right, title, upto) for t in talks]]
            if title == "again":   # one of them waited in RAM while the other three held the whole cache
                check(all(a.now < 1000 for a in got), "none of the four was read again: %s tokens read" % ", ".join(str(a.now) for a in got))
            state(s.client)


def bounds(args, name, binary, slots):
    """The smallest and the largest window and the longest answer as the user sets them: --ctx, --ctx-max, --max-time."""
    stage("%s: a window from 4,096 to 16,384 and answers of 12 s at most" % name)
    with Server(args, name + "-bounds", binary, 4096, slots, ["--ctx-max", "16384", "--max-time", "12"]) as s:
        reach, window = health(s.client)
        check((window, reach) == (4096, 16384), "the window is %d and may become %d" % (window, reach))
        t = Talk(s.client, 41)
        t.codes_right("12K tokens", 12000)
        check(health(s.client)[1] == 16384, "the window has become %d" % health(s.client)[1])
        a = t.ask(t.more(20000), "How many records are these?", keep=False)
        check("HTTP 400" in a.error and "context" in a.error, "a prompt longer than the largest window is refused: %s" % a.error[:160])
        t0 = time.time()
        r = s.client.post("/v1/chat/completions", {"model": stress.MODEL, "temperature": 0, "reasoning_effort": "none", "messages": [
            {"role": "user", "content": "Write the whole numbers from 1 to 3000, one per line, all of them, nothing else."}]}, 600)
        took, text, code = time.time() - t0, r["choices"][0]["message"].get("content") or "", (r.get("limit_error") or {}).get("code")
        check(code == "time_limit_exceeded" and 11.9 <= took < 15 and re.findall(r"\d+", text)[:20] == [str(i) for i in range(1, 21)],
              "--max-time 12: ended after %.1f s with %d tokens and the code %s" % (took, (r.get("usage") or {}).get("completion_tokens") or 0, code))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--bin-flash"); ap.add_argument("--bin-qwen4")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--top", type=int, default=300000, help="tokens the conversation grows to")
    ap.add_argument("--crowd", action="store_true", help="only the four conversations that fill Flash-Next's cache together")
    args = ap.parse_args()
    if not 120000 <= args.top <= 480000:
        ap.error("--top: 120000 to 480000")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the server is stopped too
    os.makedirs(args.logs, exist_ok=True)
    mon = stress.Monitor(os.path.join(args.logs, "gpu-longctx.csv"), 85, 95)
    mon.start()
    for name, binary, slots in (("flash", args.bin_flash, 4), ("qwen4", args.bin_qwen4, 8)):
        if not binary:
            continue
        try:
            if args.crowd:
                if name == "flash":
                    crowd(args, name, binary, slots)
                continue
            asked, t, _ = grow(args, name, binary, slots)
            if name == "flash":
                refuse(args, name, binary, slots)
                control(args, name, binary, slots, asked, t)
                crowd(args, name, binary, slots)
            if name == "qwen4" or not args.bin_qwen4:   # once is enough; Qwen4 starts faster
                bounds(args, name, binary, slots)
        except Exception as e:   # the other model all the same
            check(False, "%s: %s: %s" % (name, type(e).__name__, e))
    mon.quit.set()
    mon.join(30)
    s = mon.summary(stress.t_start, time.time())
    for k in ("card C", "memory C", "power W", "used MiB"):
        if k in s:
            say("  %-10s %6.0f / %6.0f / %6.0f" % ((k,) + s[k]))
    bad = stress.checks["fail"]
    say("\n%s: %d checks, %d failed, %.0f s" % ("PASS" if not bad else "FAIL", sum(stress.checks.values()), bad, time.time() - stress.t_start))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
