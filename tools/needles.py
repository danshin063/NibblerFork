#!/usr/bin/env python3
"""needles.py - are wrong answers from very long texts the model's doing or the engine's? The same conversation goes to Nibbler and to
other engines on the same weights: 100K, 200K and 300K tokens of numbered records with random codes, and after each part questions for
three codes. The history always holds the RIGHT answers, whatever a server said, so that every server reads the same text every time.
Drafts are off everywhere but on Nibbler, where they are part of the server as it is used. Standard library only.

  needles.py --logs cmp-logs --models /mnt/1tbm2ssd/NibblerModels --bin-qwen4 build/cmp/bin/nibbler --bin-flash build/flash/bin/nibbler
             --vllm toolchain/vllm [--llama llama-server --gguf qwen4.gguf --gguf-flash flash.gguf --gguf-table table.gguf]

tools/cmp170hx.sh needles builds and runs it. Nothing is downloaded or converted. Wrong codes are the result, not a failure: the exit
code is 1 only when a server did not answer everything.
"""
import argparse, json, os, random, re, signal, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare                                                                  # noqa: E402
import longctx                                                                  # noqa: E402
import stress                                                                   # noqa: E402

MOST = {"qwen4": 1048576, "flash": 262144}      # max_position_embeddings: the longest text each model is made for (vLLM takes no more)
PER = 28.4         # tokens of a record, measured with the models' tokenizer
ANSWER = 3000      # tokens an answer may take, reasoning included


class Exam:
    """The conversation: the same for every server, whatever it answers."""

    def __init__(self, lengths, questions):
        rng = random.Random(11)
        self.first, self.codes, self.turns = rng.randrange(1, 900000), [], []      # turns: (length, new text, question, records)
        for length in lengths:
            at, n = len(self.codes), int(length / PER)
            self.codes += [rng.randrange(10000, 100000) for _ in range(n - at)]
            text = "".join(stress.record(self.first + i, self.codes[i]) for i in range(at, n)) + "\n"
            for q in range(questions):
                picks = sorted(rng.sample(range(n), 3))
                self.turns.append((length, "" if q else text, "Which codes do the records %s have? Answer with the codes only, in this order, separated by spaces."
                                   % ", ".join("%06d" % (self.first + p) for p in picks), picks))
        self.where = {}
        for i, c in enumerate(self.codes):
            self.where.setdefault(c, []).append(i)

    def judge(self, text, picks):
        """right or not for each code; what stands in a wrong one's place"""
        got = [int(x) for x in re.findall(r"(?<!\d)\d{5}(?!\d)", text)][:3]
        ok, notes = [], []
        for k, p in enumerate(picks):
            g = got[k] if k < len(got) else None
            ok.append(g == self.codes[p])
            if not ok[-1]:
                near = min(self.where.get(g, []), key=lambda i: abs(i - p), default=None)
                notes.append("record %06d: %s" % (self.first + p, "no code" if g is None else "%05d, no record's code" % g if near is None else
                                                  "%05d, the code of %06d (%+d)" % (g, self.first + near, near - p)))
        return ok, notes


def asker(exam, args):
    """takes the place of compare.measure: compare.py's own ways to start each engine, with these questions"""
    def ask_all(run, sizes=None, patience=None, _exam=None):
        out, messages, end = {"errors": [], "answers": []}, [], time.time() + args.minutes * 60
        for k, (length, text, question, picks) in enumerate(exam.turns):
            left = end - time.time()
            if left < 30:
                out["errors"].append("the time was up after %d of %d questions" % (k, len(exam.turns)))
                break
            messages.append({"role": "user", "content": text + question})
            a = run.ask(messages, ANSWER, timeout=left)
            if "error" in a:
                out["errors"].append("question %d: %s" % (k + 1, a["error"]))
                break
            ok, notes = exam.judge(a["text"], picks)
            out["answers"].append({"length": length, "read": a["read"], "ok": ok, "text": a["text"][-200:], "notes": notes,
                                   "first_s": a["first_s"], "write_s": a["write_s"], "wrote": a["wrote"]})
            print("  %3dK %6d tokens, first token after %6.1f s, %4d written at %5.1f tok/s: %d of 3%s" % (
                length // 1000, a["read"], a["first_s"], a["wrote"], (a["wrote"] - 1) / max(a["write_s"], 1e-6), sum(ok), "".join("; " + n for n in notes)), flush=True)
            messages.append({"role": "assistant", "content": " ".join("%05d" % exam.codes[p] for p in picks)})
        for e in out["errors"]:
            print("  FAIL " + e, flush=True)
        return out
    return ask_all


def nibbler(args, name, binary, ctx):
    more = ["--kv-gib", "%.1f" % ((ctx + 13 * 256) * 28288 / 2 ** 30 + 0.05), "--host-cache-gib", "8"] if name == "flash" else []
    print("\n== Nibbler, %s" % name, flush=True)
    with longctx.Server(args, "needles-" + name, binary, ctx, 4, more) as s:
        compare.Guard.stop = s.p.kill
        url = "http://127.0.0.1:%d" % args.port
        model, _ = compare.up(url, 60, lambda: s.p.poll() is None)
        return compare.measure(compare.Run(url, model)) if model else {"errors": ["did not start"], "answers": []}


def servers(args, model, top):
    ctx, room = min((top + 20000) // 256 * 256, MOST[model]), [top + 8000]      # vllm() adds 8192
    if model == "qwen4":
        if args.bin_qwen4:
            yield "Nibbler", lambda: nibbler(args, model, args.bin_qwen4, ctx)
        for n in (11, 4) if args.vllm else ():      # the folder whose weights are there now
            d = os.path.join(args.vllm, "models/qwen4-nvfp4-%d" % n)
            if os.path.exists(os.path.join(d, "config.json")) and os.path.exists(os.path.join(args.models, "qwen4-nvfp4/model-00001-of-%05d.safetensors" % n)):
                yield "vLLM", lambda: compare.vllm(args, room, "needles-vllm-qwen4", d, ["--max-num-seqs", "1"], "qwen4")
                break
        if args.llama and args.gguf:
            yield "llama.cpp", lambda: compare.llama(args, room, "needles-llama-qwen4", None, False, [
                args.llama, "--host", "127.0.0.1", "--port", str(args.port + 2), "-m", args.gguf, "-ngl", "99", "-fa", "on", "-np", "1",
                "-c", str(ctx), "-b", "8192", "-ub", "2048"])
        return
    if args.bin_flash:
        yield "Nibbler", lambda: nibbler(args, model, args.bin_flash, ctx)
    d = os.path.join(args.models, "qwen3.8-flash-next-nvfp4")
    if args.vllm and os.path.exists(os.path.join(d, "config.json")):
        yield "vLLM", lambda: vllm_flash(args, room, d)
    if args.llama and args.gguf_flash:
        yield "llama.cpp", lambda: compare.llama_flash(args, room, "needles-llama-flash", ["--moe-cache-fit"], False)


def vllm_flash(args, room, d):
    """compare.vllm_flash leaves 8 GiB of the card for a cache of 72K tokens and the buffers; this cache alone takes that (28 KB a token)"""
    total = (stress.num((stress.smi(["memory.total"]) or ["0"])[0]) or 0) / 1024
    off = max(0, int(73 + 8 + room[0] * 28288 / 2 ** 30 - 0.92 * total + 1))
    if compare.ram()[0] < 48 + off + 10:
        print("SKIP   vLLM, Flash-Next: needs about %d GiB of free RAM, there are %.0f" % (48 + off + 10, compare.ram()[0]), flush=True)
        return None
    r = None
    for more in (off, off + 6, off + 12):
        print("\nvLLM, Flash-Next: %d GiB of the experts in the RAM" % more, flush=True)
        r = compare.vllm(args, room, "needles-vllm-flash-%d" % more, d, ["--cpu-offload-gb", str(more), "--cpu-offload-params", "w13_weight", "w2_weight",
                                                                         "--max-num-seqs", "1"], "qwen3")
        if r["errors"] != ["did not start"] or not compare.wait_free(120):
            break
    return r


def table(exam, title, got, lengths):
    print("\nRESULT %s: codes given back right" % title)
    print("  %-10s %s %10s" % ("", "".join("%12s" % ("%dK" % (n // 1000)) for n in lengths), "together"))
    for name, r in got.items():
        cell = lambda v: "%d of %d" % (sum(v), len(v)) if v else "-"
        per = [[x for a in r["answers"] if a["length"] == n for x in a["ok"]] for n in lengths]
        print("  %-10s %s %10s%s" % (name, "".join("%12s" % cell(v) for v in per), cell(sum(per, [])), "   (%s)" % "; ".join(r["errors"]) if r["errors"] else ""))
    ours = got.get("Nibbler")
    for name, r in got.items():
        if name == "Nibbler" or not ours:
            continue
        # only the questions that both answered
        pairs = [(x, y) for a, b in zip(ours["answers"], r["answers"]) for x, y in zip(a["ok"], b["ok"])]
        print("  Nibbler and %s, the same %d codes: both right %d, only Nibbler wrong %d, only %s wrong %d, both wrong %d" % (
            name, len(pairs), sum(x and y for x, y in pairs), sum(y and not x for x, y in pairs), name, sum(x and not y for x, y in pairs), sum(not x and not y for x, y in pairs)))
        print("  %s and Nibbler: %d of %d final answers (three codes each, without the reasoning) are the same" % (name, sum(a["text"] == b["text"] for a, b in zip(ours["answers"], r["answers"])), min(len(ours["answers"]), len(r["answers"]))))
        other = [(a["read"], b["read"]) for a, b in zip(ours["answers"], r["answers"]) if a["read"] != b["read"]]
        if other:
            print("  NOTE: the prompts are not the same text for both: %d questions differ in their tokens, the first %d and %d" % (len(other), *other[0]))
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--bin-qwen4"); ap.add_argument("--bin-flash"); ap.add_argument("--vllm"); ap.add_argument("--cuda"); ap.add_argument("--gcc")
    ap.add_argument("--llama"); ap.add_argument("--gguf"); ap.add_argument("--gguf-flash"); ap.add_argument("--gguf-table")
    ap.add_argument("--only", choices=["qwen4", "flash"]); ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--lengths", default="100000,200000,300000"); ap.add_argument("--questions", type=int, default=10, help="after each length")
    ap.add_argument("--minutes", type=float, default=90, help="the longest one server may take")
    args = ap.parse_args()
    args.patience, args.gguf_mtp, args.humaneval, args.gguf_draft = 0, None, None, None      # what compare.py's functions ask for
    lengths = sorted(int(x) for x in args.lengths.split(","))
    if not 2000 <= lengths[0] or lengths[-1] > 480000 or not 1 <= args.questions <= 30:
        ap.error("--lengths: 2000 to 480000; --questions: 1 to 30")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the servers are stopped too
    os.makedirs(args.logs, exist_ok=True)
    everything, bad = {}, 0
    for model, title in (("qwen4", "Qwen4-35B-A3B"), ("flash", "Qwen3.8-Flash-Next")):
        if args.only not in (None, model):
            continue
        got = everything[title] = {}
        mine = sorted({min(n, MOST[model] - 17144) for n in lengths})      # room for the questions, an answer and what vLLM is given on top
        exam = Exam(mine, args.questions)
        compare.measure = asker(exam, args)
        for name, start in servers(args, model, mine[-1]):
            if not compare.wait_free(120) or (model == "flash" and name == "Nibbler" and not compare.wait_ram(95, 180)):
                print("FAIL   %s, %s: the card or the RAM did not become free" % (name, title), flush=True)
                bad = 1
                continue
            compare.cool()
            with compare.Guard(args, name):
                try:
                    r = start()
                except Exception as e:      # the other servers all the same
                    print("FAIL   %s: %s: %s" % (name, type(e).__name__, e), flush=True)
                    r = {"errors": ["%s: %s" % (type(e).__name__, e)]}
            if compare.Guard.why:
                r = dict(r or {}, errors=[compare.Guard.why])
            if r is None:
                bad = 1
                continue
            r.setdefault("answers", [])
            got[name], bad = r, bad or bool(r["errors"])
            with open(os.path.join(args.logs, "needles.json"), "w") as f:
                json.dump(everything, f, indent=1)
        table(exam, title, got, mine)
        if len(got) < 2:
            print("NOTE   nothing to compare with: vLLM (tools/get-vllm.sh) or a GGUF is not here", flush=True)
            bad = 1
    print("\n%s: %.0f min" % ("FAIL, not every server answered everything" if bad else "PASS: every server answered everything", (time.time() - stress.t_start) / 60))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
