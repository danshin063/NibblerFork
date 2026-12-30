#!/usr/bin/env python3
"""stress.py - the whole server under load on the CMP 170HX: pictures, video, eight requests at once, prompts up to the
context's end, then a mixed load for some minutes with the card's temperatures watched. Every question has one right
answer that this script knows. Standard library only; ffmpeg only for the video. tools/cmp170hx.sh stress runs it.

  stress.py --bin build/cmp/bin/nibbler --models /mnt/1tbm2ssd/NibblerModels --logs cmp-logs [--minutes 10]
  stress.py --url http://127.0.0.1:8085 --logs cmp-logs        a server that already runs (left running)

The load stops when the card reaches --max-temp (85 C) or its memory --max-mem-temp (95 C): the maximum operating
temperatures nvidia-smi gives for this card. Exit code 0: every check passed.
"""
import argparse, base64, json, os, random, re, shutil, signal, struct, subprocess, sys, tempfile, threading, time
import urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

MODEL = "qwen4-35b-a3b-nibbler"
checks = {"ok": 0, "fail": 0}
t_start = time.time()


def say(text=""):
    print(text, flush=True)


def check(ok, text):
    checks["ok" if ok else "fail"] += 1
    say("%s %s" % ("CHECK ok  " if ok else "CHECK FAIL", text))
    return ok


# ---------------------------------------------------------------------------------------------------- the card
FIELDS = ["temperature.gpu", "temperature.memory", "power.draw", "clocks.sm", "memory.used", "utilization.gpu",
          "clocks_event_reasons.active", "power.limit"]
ECC = ["ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total"]
# The reasons that mean "too hot or too little power"; idle, the clocks asked for and the plain power cap are not faults
HOT = {0x08: "hardware slowdown", 0x20: "software thermal slowdown", 0x40: "hardware thermal slowdown",
       0x80: "power brake"}
POWER_CAP = 0x04


def smi(fields):
    try:
        out = subprocess.run(["nvidia-smi", "-i", os.environ.get("NIBBLER_SMI_GPU", "0"), "--query-gpu=" + ",".join(fields),
                              "--format=csv,noheader,nounits"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20).stdout
        return [x.strip() for x in out.strip().splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


class Monitor(threading.Thread):
    """One sample every 2 s into gpu-stress.csv; `too_hot` is set once a limit is reached."""

    def __init__(self, path, max_temp, max_mem):
        super().__init__(daemon=True)
        self.path, self.max_temp, self.max_mem = path, max_temp, max_mem
        self.too_hot, self.quit = threading.Event(), threading.Event()
        self.rows, self.why, self.missed = [], "", 0

    def run(self):
        with open(self.path, "w") as f:
            f.write("seconds," + ",".join(FIELDS) + "\n")
            while not self.quit.is_set():
                v = smi(FIELDS)
                if v and len(v) == len(FIELDS):
                    self.rows.append([time.time()] + v)
                    f.write("%.0f,%s\n" % (time.time() - t_start, ",".join(v)))
                    f.flush()
                    for name, value, limit in (("card", num(v[0]), self.max_temp), ("memory", num(v[1]), self.max_mem)):
                        if value is not None and value >= limit and not self.too_hot.is_set():
                            self.why = "%s at %.0f C (limit %.0f)" % (name, value, limit)
                            self.too_hot.set()
                else:
                    self.missed += 1
                self.quit.wait(2)

    def summary(self, since, until):
        rows = [r for r in self.rows if r[0] >= since and (until is None or r[0] <= until)]
        top = max([num(r[4]) or 0 for r in self.rows] or [0])
        col = lambda i: [x for x in (num(r[i + 1]) for r in rows) if x is not None]
        out = {"samples": len(rows), "top clock": top}
        for i, name in enumerate(("card C", "memory C", "power W", "clock MHz", "used MiB")):
            c = col(i)
            if c:
                out[name] = (min(c), sum(c) / len(c), max(c))
        reasons = []
        for r in rows:
            try:
                reasons.append(int(r[7], 16))
            except ValueError:
                pass
        out["hot"] = {text: sum(1 for x in reasons if x & bit) for bit, text in HOT.items() if any(x & bit for x in reasons)}
        limits = [x for x in (num(r[8]) for r in rows) if x is not None]
        out["limit"] = (min(limits), max(limits)) if limits else None
        out["power cap"] = sum(1 for x in reasons if x & POWER_CAP)
        return out


# ---------------------------------------------------------------------------------------------------- requests
class Client:
    def __init__(self, url, key):
        self.url, self.key = url.rstrip("/"), key

    def post(self, path, body, timeout=900):
        head = {"Content-Type": "application/json"}
        if self.key:
            head["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), head)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError("HTTP %d: %s" % (e.code, e.read()[:400].decode("utf-8", "replace"))) from None

    def tokens(self, text):
        r = self.post("/tokenize", {"content": text})
        return len(r["tokens"])


salt_lock, salt_next = threading.Lock(), [0]


def salt():   # a salt of its own: the request reads its whole prompt instead of taking it from the cache
    with salt_lock:
        salt_next[0] += 1
        return "stress-%d-%d" % (os.getpid(), salt_next[0])


class Task:
    """A question, the regular expressions its answer must match in this order, and what it is."""

    def __init__(self, kind, content, want, max_tokens=4000, effort="low"):
        self.kind, self.content, self.want, self.max_tokens, self.effort = kind, content, want, max_tokens, effort

    def ask(self, client):
        t0 = time.time()
        try:
            r = client.post("/v1/chat/completions",
                            {"model": MODEL, "temperature": 0, "max_tokens": self.max_tokens, "reasoning_effort": self.effort,
                             "cache_salt": salt(), "messages": [{"role": "user", "content": self.content}]})
            m, c = r["choices"][0]["message"], r["choices"][0]
            text = m.get("content") or ""
            return Answer(self, text, m.get("reasoning_content") or "", c.get("finish_reason"), r.get("usage") or {},
                          r.get("timings") or {}, time.time() - t0, "")
        except Exception as e:   # a lost connection, a time limit, a refused request: each is a result, not an end
            return Answer(self, "", "", "", {}, {}, time.time() - t0, "%s: %s" % (type(e).__name__, e))


class Answer:
    def __init__(self, task, text, thinking, finish, usage, timings, seconds, error):
        self.task, self.text, self.thinking, self.finish = task, text, thinking, finish
        self.usage, self.timings, self.seconds, self.error = usage, timings, seconds, error
        flat, at, self.right = text.lower().replace(",", ""), 0, not error
        for w in task.want:
            m = re.compile(w).search(flat, at)
            if not m:
                self.right = False
                break
            at = m.end()
        self.wrote = int(usage.get("completion_tokens") or 0)
        self.read = int(usage.get("prompt_tokens") or 0)

    def why(self):
        if self.error:
            return self.error
        return "finish %s, wanted %s in order, got: %s" % (self.finish, self.task.want, self.text[-300:].replace("\n", " "))

    def speed(self):
        t = self.timings
        return "read %d at %.0f tok/s, wrote %d at %.0f tok/s, %.1f s" % (
            self.read, t.get("prompt_per_second") or 0, self.wrote, t.get("predicted_per_second") or 0, self.seconds)


# ---------------------------------------------------------------------------------------------------- questions
SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
            "8": "abcdefg", "9": "abcdfg"}


def png(w, h, rgb):
    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))
    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            part(b"IDAT", zlib.compress(rows, 6)) + part(b"IEND", b""))


def digits_png(text, unit=20, ink=(20, 20, 20), paper=(250, 250, 250)):
    """The digits as on a seven-segment display: each 5 x 9 units in an 8 x 13 field."""
    w, h = 8 * unit * len(text) + 2 * unit, 13 * unit
    rgb = bytearray(bytes(paper) * (w * h))
    boxes = {"a": (0, 0, 5, 1), "b": (4, 0, 1, 5), "c": (4, 4, 1, 5), "d": (0, 8, 5, 1), "e": (0, 4, 1, 5),
             "f": (0, 0, 1, 5), "g": (0, 4, 5, 1)}
    for i, ch in enumerate(text):
        for s in SEGMENTS[ch]:
            x, y, bw, bh = (v * unit for v in boxes[s])
            x += (2 + 8 * i) * unit
            y += 2 * unit
            for row in range(y, y + bh):
                rgb[(row * w + x) * 3:(row * w + x + bw) * 3] = bytes(ink) * bw
    return png(w, h, bytes(rgb))


def halves_png(left, right, size=1024):
    row = bytes(left) * (size // 2) + bytes(right) * (size - size // 2)
    return png(size, size, row * size)


def media(kind, mime, data, question):
    url = "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())
    return [{"type": kind, kind: {"url": url}}, {"type": "text", "text": question}]


def digits_task(rng, unit=20):
    n = str(rng.randrange(1000, 10000))
    return Task("picture", media("image_url", "image/png", digits_png(n, unit),
                                 "Which number is shown in this picture? Answer with the digits only."), [r"(?<!\d)%s(?!\d)" % n])


def sum_task(rng):
    a, b = rng.randrange(100, 1000), rng.randrange(12, 100)
    return Task("arithmetic", "What is %d * %d? Answer with the number." % (a, b), [r"(?<!\d)%d(?!\d)" % (a * b)])


def code_task(rng):
    k = rng.randrange(1000, 10000)
    what = rng.choice(["an LRU cache", "a binary heap", "a ring buffer", "a trie", "a thread pool", "an interval tree"])
    return Task("code", "Write %s in C++20 with a test in main(). The last line of your answer must be exactly: DONE %d" %
                (what, k), [r"done %d" % k], 16000)


WORDS = "amber birch cedar delta ember falcon garnet harbor indigo juniper kestrel lagoon maple nectar onyx pepper".split()


def record(i, code):
    return "Record %06d: the %s %s depot keeps its spare key under code %05d.\n" % (
        i, WORDS[i * 7 % 16], WORDS[(i // 16 + 3 * i) % 16], code)


class Book:
    """Numbered records with random codes: a text of any length, and questions about places in it."""

    def __init__(self, client):
        rng = random.Random(1)
        sample = "".join(record(i, rng.randrange(10000, 100000)) for i in range(400))
        self.per = client.tokens(sample) / 400

    def task(self, rng, tokens, at=(0.03, 0.5, 0.97)):
        n = max(20, int((tokens - 150) / self.per))
        first = rng.randrange(1, 900000)
        codes = [rng.randrange(10000, 100000) for _ in range(n)]
        picks = [int(n * a) for a in at]
        text = "".join(record(first + i, c) for i, c in enumerate(codes))
        ask = ", ".join("%06d" % (first + p) for p in picks)
        return Task("long", "Here is a list of records.\n\n" + text + "\nWhich codes do the records %s have? Answer with the "
                    "codes only, in this order, separated by spaces." % ask, [r"(?<!\d)%d(?!\d)" % codes[p] for p in picks])


# ---------------------------------------------------------------------------------------------------- the stages
def stage(title):
    say("\n== %s (%.0f s)" % (title, time.time() - t_start))


def one(client, task, text):
    a = task.ask(client)
    check(a.right, "%s: %s%s" % (text, a.speed(), "" if a.right else "; " + a.why()))
    return a


def pictures(client, rng):
    stage("pictures")
    first = digits_task(rng)
    a = one(client, first, "four digits")
    b = one(client, first, "the same picture again (from the picture cache)")
    if a.right and b.right:
        say("     the two answers are %s" % ("equal" if (a.text, a.thinking) == (b.text, b.thinking) else "worded differently"))
    one(client, digits_task(rng, 60), "four digits, 2040 x 780")
    one(client, Task("picture", media("image_url", "image/png", halves_png((220, 20, 20), (20, 40, 220)),
                                      "This picture has two halves. Name the colour of the left half, then of the right half."),
                     ["red", "blue"]), "two colours, 1024 x 1024")


def video(client):
    stage("video")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        say("SKIP   ffmpeg and ffprobe are not on the PATH")
        return
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clip.mp4")
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        for c in ("red", "green", "blue"):
            cmd += ["-f", "lavfi", "-i", "color=c=%s:s=640x360:r=10:d=2" % c]
        cmd += ["-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0", "-c:v", "mpeg4", "-q:v", "3", path]
        # Without a terminal: cmp170hx.sh runs this script in a background process group (timeout), and a program there that
        # reads the terminal is stopped by the kernel for good
        try:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            problem = r.stderr[:300] if r.returncode != 0 else ""
        except subprocess.TimeoutExpired:
            problem = "no end after 60 s"
        if problem:
            check(False, "ffmpeg did not make the clip: " + problem)
            return
        with open(path, "rb") as f:
            data = f.read()
    one(client, Task("video", media("video_url", "video/mp4", data,
                                    "The whole screen changes its colour during this video. Name the colours in the order they appear."),
                     ["red", "green", "blue"]), "three colours in 6 s")


def together(client, rng):
    stage("eight requests at once")
    tasks = [sum_task(rng), sum_task(rng), code_task(rng), code_task(rng), digits_task(rng), digits_task(rng), sum_task(rng),
             code_task(rng)]
    alone = [t.ask(client) for t in tasks]
    for t, a in zip(tasks, alone):
        check(a.right, "alone, %s: %s%s" % (t.kind, a.speed(), "" if a.right else "; " + a.why()))
    t0 = time.time()
    with ThreadPoolExecutor(len(tasks)) as ex:
        both = list(ex.map(lambda t: t.ask(client), tasks))
    wall = time.time() - t0
    for t, a in zip(tasks, both):
        check(a.right, "together, %s: %s%s" % (t.kind, a.speed(), "" if a.right else "; " + a.why()))
    same = sum((a.text, a.thinking) == (b.text, b.thinking) for a, b in zip(alone, both))
    say("     %d of %d answers are word for word those of the request alone%s" % (
        same, len(tasks), "" if same == len(tasks) else " (NOTE: the kernels give each row the same bits in any company)"))
    say("SPEED  eight at once: %d tokens written in %.1f s = %.0f tok/s in all; alone one after another %.1f s" % (
        sum(a.wrote for a in both), wall, sum(a.wrote for a in both) / wall, sum(a.seconds for a in alone)))


def long_prompts(client, rng, book, ctx, stop):
    stage("long prompts")
    for tokens in (8000, 32000, 64000, 128000, ctx - 6000):
        if tokens > ctx - 6000 or stop.is_set():
            continue
        one(client, book.task(rng, tokens), "%d tokens" % tokens)
    if stop.is_set():
        return
    size = min(60000, (ctx - 6000) // 2)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda t: t.ask(client), [book.task(rng, size) for _ in range(4)]))
    for a in got:
        check(a.right, "four prompts of %d tokens at once: %s%s" % (size, a.speed(), "" if a.right else "; " + a.why()))


def repeats(text):   # a text that goes round in circles: its end packs to almost nothing
    end = text[-4000:].encode()
    return len(end) > 1000 and len(zlib.compress(end, 9)) < len(end) / 15


def ask_again(client, done, logs, stop):
    """Every answer of the load that was not right, once more and alone. The server gives a request the same words in any
    company, so the same words alone are the model's own mistake; other words mean that the load changed the numbers."""
    bad = [a for _, a in done if not a.right and not a.error]
    if not bad:
        return
    stage("the %d answers that were not right, asked again alone" % len(bad))
    kept, changed, own = [], 0, {}
    for i, a in enumerate(bad):
        b = a.task.ask(client) if i < 12 and not stop.is_set() else None
        same = None if b is None or b.error else (a.text, a.thinking) == (b.text, b.thinking)
        what = ("cut at the token limit, " + ("REPEATS itself" if repeats(a.text or a.thinking) else "still writing")
                if a.finish == "length" else "wrong")
        if same is False:
            changed += 1
        else:
            own[a.task.kind] = own.get(a.task.kind, 0) + 1
        say("  %-10s %s; alone: %s; %s" % (a.task.kind, what, {None: "not asked", True: "the same words", False: "OTHER WORDS" + (
            ", right" if b and b.right else ", not right either")}[same], a.why()))
        kept.append({"kind": a.task.kind, "what": what, "same_alone": same, "want": a.task.want, "finish": a.finish,
                     "text": a.text, "thinking": a.thinking, "alone": b.text if b else None,
                     "alone_thinking": b.thinking if b else None, "question": str(a.task.content)[-300:]})
    with open(os.path.join(logs, "stress-wrong.json"), "w") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)
    check(not changed, "the load changed no answer: %d of %d asked again came back in other words" % (changed, min(12, len(bad))))
    for kind, n in sorted(own.items()):
        total = sum(a.task.kind == kind for _, a in done)
        check(n <= max(1, total // 10), "%s: %d of %d not right for the model itself (bound: one in ten)" % (kind, n, total))
    check(not any(repeats(a.text or a.thinking) for a in bad), "no answer goes round in circles")


def soak(client, book, minutes, slots, stop, logs):
    stage("mixed load, %g minutes, %d requests at once" % (minutes, slots))
    t0, end, done, lock = time.time(), time.time() + 60 * minutes, [], threading.Lock()
    broken = threading.Event()

    def worker(n):
        rng, errors = random.Random(1000 + n), 0
        while time.time() < end and not stop.is_set() and not broken.is_set():
            x = rng.random()
            if x < 0.40: t = code_task(rng)
            elif x < 0.65: t = sum_task(rng)
            elif x < 0.80: t = digits_task(rng, rng.choice([10, 20, 40]))
            else: t = book.task(rng, rng.choice([3000, 8000, 20000, 40000]))
            a = t.ask(client)
            with lock:
                done.append((time.time() - t0, a))
            if a.error:
                errors += 1
                if errors >= 3:   # the server is gone or stuck: more of the same tells nothing new
                    broken.set()
                stop.wait(1)
    threads = [threading.Thread(target=worker, args=(n,), daemon=True) for n in range(slots)]
    for t in threads:
        t.start()
    minute = 0
    while any(t.is_alive() for t in threads):
        time.sleep(0.5)
        if int((time.time() - t0) / 60) > minute:
            minute = int((time.time() - t0) / 60)
            with lock:
                last = [a for at, a in done if at > 60 * (minute - 1)]
                bad = sum(not a.right for _, a in done)
            v = smi(FIELDS) or ["?"] * len(FIELDS)
            say("  minute %2d: %3d answers, %6d tokens written, %7d read; %d wrong so far; card %s C, memory %s C, %s W, %s MHz" % (
                minute, len(last), sum(a.wrote for a in last), sum(a.read for a in last), bad, v[0], v[1], v[2], v[3]))
    wall = time.time() - t0
    for kind in sorted({a.task.kind for _, a in done}):
        mine = [a for _, a in done if a.task.kind == kind]
        bad = [a for a in mine if not a.right]
        lost = [a for a in bad if a.error]
        (check if lost or not bad else lambda _, text: say("NOTE       " + text))(
            not lost, "%s: %d of %d right, %d cut at the token limit, %d without an answer" % (
                kind, len(mine) - len(bad), len(mine), sum(a.finish == "length" for a in bad), len(lost)))
        for a in lost[:3]:
            say("       " + a.why())
    check(bool(done) and not broken.is_set(), "the server answered to the end")
    wrote, read = sum(a.wrote for _, a in done), sum(a.read for _, a in done)
    say("SPEED  mixed load: %d requests in %.0f s, %d tokens written (%.0f tok/s), %d read (%.0f tok/s)" % (
        len(done), wall, wrote, wrote / wall, read, read / wall))
    t1 = time.time()
    if not broken.is_set():
        ask_again(client, done, logs, stop)
    return t0, t1


# ---------------------------------------------------------------------------------------------------- the server
def start_server(args, log):
    cmd = [args.bin, "--models", args.models, "--port", str(args.port), "--ctx", str(args.ctx), "--slots", str(args.slots)]
    if args.model_dir:
        cmd += ["--model-dir", args.model_dir]
    cmd += getattr(args, "more", None) or []
    say("$ " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600 and p.poll() is None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % args.port, timeout=2):
                say("up after %.0f s" % (time.time() - t0))
                return p
        except (OSError, urllib.error.URLError):
            time.sleep(0.5)
    if p.poll() is None:
        p.kill()
        p.wait()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin"); ap.add_argument("--models"); ap.add_argument("--model-dir")
    ap.add_argument("--url"); ap.add_argument("--key", default="")
    ap.add_argument("--logs", required=True)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ctx", type=int, default=196608)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--max-temp", type=float, default=85)
    ap.add_argument("--max-mem-temp", type=float, default=95)
    args = ap.parse_args()
    if not args.url and not (args.bin and args.models):
        ap.error("--bin and --models, or --url")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the server is stopped too
    os.makedirs(args.logs, exist_ok=True)
    log_path = os.path.join(args.logs, "nibbler-stress.log")
    mon = Monitor(os.path.join(args.logs, "gpu-stress.csv"), args.max_temp, args.max_mem_temp)
    ecc0, server, load_from, load_to = smi(ECC), None, time.time(), None
    if not args.url:
        used = smi(["memory.used"])
        if used and (num(used[0]) or 0) > 3000:
            say("FAIL   %s MiB of the card are in use. Stop the other server first (installed/stop-nibbler.sh, ollama stop <model>)." % used[0])
            return 1
    log = open(log_path, "w")
    mon.start()
    try:
        if not args.url:
            server = start_server(args, log)
            if not server:
                log.flush()
                say("FAIL   the server did not come up; the end of its log:")
                with open(log_path, errors="replace") as f:
                    say("".join(f.readlines()[-40:]))
                return 1
        client = Client(args.url or "http://127.0.0.1:%d" % args.port, args.key)
        rng, hot = random.Random(170), mon.too_hot
        book = Book(client)
        probe = Task("same", "Explain in about 150 words how a helicopter hovers.", [r"rotor"], 3000)
        before = one(client, probe, "a text to compare with at the end")
        pictures(client, rng)
        video(client)
        together(client, rng)
        long_prompts(client, rng, book, args.ctx, hot)
        if not hot.is_set():
            load_from, load_to = soak(client, book, args.minutes, args.slots, hot, args.logs)
        stage("after the load")
        after = one(client, probe, "the first text again")
        check((before.text, before.thinking) == (after.text, after.thinking), "it is word for word the same as before the load")
        if server:
            check(server.poll() is None, "the server is still the same process")
    finally:
        if server and server.poll() is None:
            server.send_signal(signal.SIGTERM)
            try:
                code = server.wait(60)
                check(code == 0, "the server stopped on request (exit %d)" % code)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                check(False, "the server stopped on request (it did not within 60 s)")
        elif server:
            check(False, "the server ended by itself (exit %s); see nibbler-stress.log" % server.returncode)
        mon.quit.set()
        mon.join(30)
        log.close()
    s = mon.summary(load_from, load_to)
    say("\n== the card during the load (%d samples, lowest / mean / highest)" % s["samples"])
    for name in ("card C", "memory C", "power W", "clock MHz", "used MiB"):
        if name in s:
            say("  %-10s %6.0f / %6.0f / %6.0f" % ((name,) + s[name]))
    if s["samples"]:
        say("  nvidia-smi names the power limit as the brake in %d of %d samples" % (s["power cap"], s["samples"]))
        if "clock MHz" in s and s["clock MHz"][1] < 0.97 * s["top clock"]:
            say("NOTE   the clock was %.0f %% below its highest (%.0f MHz) on average, at %.0f C" % (
                100 - 100 * s["clock MHz"][1] / s["top clock"], s["top clock"], s.get("card C", (0, 0, 0))[1]))
        if s["limit"]:
            say("%s the power limit was %.0f to %.0f W%s" % ("NOTE  " if s["limit"][0] < s["limit"][1] else "      ", *s["limit"],
                ": something on this machine changed it during the load" if s["limit"][0] < s["limit"][1] else ""))
        check(not s["hot"], "no thermal slowdown" + ("" if not s["hot"] else ": " + ", ".join("%s in %d samples" % x for x in s["hot"].items())))
        check(not mon.too_hot.is_set(), "temperatures below the limits" + ("" if not mon.why else ": the load was stopped, " + mon.why))
    else:
        check(False, "nvidia-smi gave no samples: the temperatures were not watched")
    ecc1 = smi(ECC)
    if ecc0 and ecc1 and all(num(x) is not None for x in ecc0 + ecc1):
        d = [num(b) - num(a) for a, b in zip(ecc0, ecc1)]
        check(d[1] == 0, "memory errors during the test: %d corrected, %d uncorrected" % tuple(d))
    else:
        say("SKIP   nvidia-smi gives no ECC counters")
    say("\n%s: %d checks, %d failed, %.0f s" % ("PASS" if not checks["fail"] else "FAIL", sum(checks.values()), checks["fail"],
                                                time.time() - t_start))
    return 1 if checks["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
