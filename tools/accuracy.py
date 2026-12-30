#!/usr/bin/env python3
"""accuracy.py - short tasks with one right answer, asked of a server by tools/compare.py --final beside HumanEval+.

  arithmetic   40 sums, products, remainders and brackets; the last number of the answer must be the result
  edit         8 pieces of this project's sources, one name replaced everywhere: the answer must be the expected text line by line.
               This is where drafts copied from the prompt do the writing, so a wrong copy would show here
  facts        24 questions, half of them in Russian, with one answer each
  records      8 texts of about 12,000 tokens with three codes to find

  accuracy.py selftest   the questions against their own answers (no server)
"""
import os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SOURCES = ["src/json/utf8.cpp", "src/engine/memplan.cpp", "src/engine/expertmove.cpp", "src/engine/ctxstore.cpp", "tools/stress.py", "tools/formats.py",
           "src/engine/expertplan.cpp", "src/load/mtp.cpp"]
WORDS = set("""alignas auto bool break case catch char class const constexpr continue default delete double else enum explicit export extern false
float inline namespace noexcept nullptr operator private public return short signed sizeof static static_assert static_cast std string struct switch template
throw true typedef typename union unsigned using vector virtual void volatile while import from print range lambda except finally global raise yield assert include
int32_t int64_t uint8_t uint16_t uint32_t uint64_t size_t""".split())
FACTS = [("What is the capital of Australia?", r"canberra"), ("Which chemical element has the symbol W?", r"tungsten|wolfram"),
         ("How many bits are in one IPv6 address?", r"\b128\b"), ("In which year did the first human land on the Moon?", r"\b1969\b"),
         ("Which planet of the Solar System has the shortest day?", r"jupiter"), ("What is the square root of 1764?", r"\b42\b"),
         ("Which HTTP status code means 'Not Found'?", r"\b404\b"), ("What is the time complexity of binary search in big O notation?", r"log"),
         ("Who wrote the novel 'Crime and Punishment'?", r"dosto[yj]?evsk"), ("How many chromosomes does a healthy human body cell have?", r"\b46\b"),
         ("What is the hexadecimal number 0xFF in decimal?", r"\b255\b"), ("Which gas makes up most of the Earth's atmosphere?", r"nitrogen"),
         ("\u041a\u0430\u043a\u043e\u0439 \u0433\u043e\u0440\u043e\u0434 - \u0441\u0442\u043e\u043b\u0438\u0446\u0430 \u041a\u0430\u043d\u0430\u0434\u044b?", r"\u043e\u0442\u0442\u0430\u0432"), ("\u041a\u0430\u043a\u043e\u0435 \u0441\u0430\u043c\u043e\u0435 \u0433\u043b\u0443\u0431\u043e\u043a\u043e\u0435 \u043e\u0437\u0435\u0440\u043e \u0432 \u043c\u0438\u0440\u0435?", r"\u0431\u0430\u0439\u043a\u0430\u043b"), ("\u0421\u043a\u043e\u043b\u044c\u043a\u043e \u0433\u0440\u0430\u0434\u0443\u0441\u043e\u0432 \u0432 \u0441\u0443\u043c\u043c\u0435 \u0443\u0433\u043b\u043e\u0432 \u0442\u0440\u0435\u0443\u0433\u043e\u043b\u044c\u043d\u0438\u043a\u0430?", r"\b180\b"),
         ("\u0412 \u043a\u0430\u043a\u043e\u043c \u0433\u043e\u0434\u0443 \u042e\u0440\u0438\u0439 \u0413\u0430\u0433\u0430\u0440\u0438\u043d \u043f\u043e\u043b\u0435\u0442\u0435\u043b \u0432 \u043a\u043e\u0441\u043c\u043e\u0441?", r"\b1961\b"), ("\u041a\u0430\u043a\u043e\u0439 \u0445\u0438\u043c\u0438\u0447\u0435\u0441\u043a\u0438\u0439 \u044d\u043b\u0435\u043c\u0435\u043d\u0442 \u043e\u0431\u043e\u0437\u043d\u0430\u0447\u0430\u0435\u0442\u0441\u044f \u0441\u0438\u043c\u0432\u043e\u043b\u043e\u043c Au?", r"\u0437\u043e\u043b\u043e\u0442"),
         ("\u041a\u0442\u043e \u043d\u0430\u043f\u0438\u0441\u0430\u043b \u0440\u043e\u043c\u0430\u043d «\u041c\u0430\u0441\u0442\u0435\u0440 \u0438 \u041c\u0430\u0440\u0433\u0430\u0440\u0438\u0442\u0430»?", r"\u0431\u0443\u043b\u0433\u0430\u043a\u043e\u0432"), ("\u0421\u043a\u043e\u043b\u044c\u043a\u043e \u0431\u0443\u0434\u0435\u0442 2 \u0432 \u0441\u0442\u0435\u043f\u0435\u043d\u0438 12?", r"4[  .,]?096"), ("\u041a\u0430\u043a\u0430\u044f \u0440\u0435\u043a\u0430 \u0441\u0430\u043c\u0430\u044f \u0434\u043b\u0438\u043d\u043d\u0430\u044f \u0432 \u0415\u0432\u0440\u043e\u043f\u0435?", r"\u0432\u043e\u043b\u0433"),
         ("\u041a\u0430\u043a\u043e\u0439 \u043e\u0440\u0433\u0430\u043d \u0447\u0435\u043b\u043e\u0432\u0435\u043a\u0430 \u0432\u044b\u0440\u0430\u0431\u0430\u0442\u044b\u0432\u0430\u0435\u0442 \u0438\u043d\u0441\u0443\u043b\u0438\u043d?", r"\u043f\u043e\u0434\u0436\u0435\u043b\u0443\u0434\u043e\u0447\u043d"), ("\u0421\u043a\u043e\u043b\u044c\u043a\u043e \u0441\u0435\u043a\u0443\u043d\u0434 \u0432 \u043e\u0434\u043d\u0438\u0445 \u0441\u0443\u0442\u043a\u0430\u0445?", r"86[  .,]?400"),
         ("\u041a\u0430\u043a\u043e\u0439 \u043f\u043e\u0440\u0442 \u043f\u043e \u0443\u043c\u043e\u043b\u0447\u0430\u043d\u0438\u044e \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u0443\u0435\u0442 HTTPS?", r"\b443\b"), ("\u041a\u0442\u043e \u043e\u0442\u043a\u0440\u044b\u043b \u043f\u0435\u0440\u0438\u043e\u0434\u0438\u0447\u0435\u0441\u043a\u0438\u0439 \u0437\u0430\u043a\u043e\u043d \u0445\u0438\u043c\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u044d\u043b\u0435\u043c\u0435\u043d\u0442\u043e\u0432?", r"\u043c\u0435\u043d\u0434\u0435\u043b\u0435\u0435\u0432")]


def sums():
    rng, out = random.Random(41), []
    for i in range(40):
        a, b, c = rng.randrange(12, 99), rng.randrange(12, 99), rng.randrange(100, 999)
        text = ["%d * %d" % (a, b), "%d + %d * %d" % (c, a, b), "(%d - %d) * %d" % (c, a, b), "%d %% %d" % (c * a, b)][i % 4]
        out.append((text, eval(text)))
    return out


def edits():
    out = []
    for path in SOURCES:
        with open(os.path.join(ROOT, path), encoding="utf-8") as f:
            lines = [x.rstrip() for x in f.read().split("\n")][30:110]
        text = "\n".join(lines).strip("\n")
        n = {}
        for w in re.findall(r"\b[a-z][a-z_]{3,}\b", text):
            n[w] = n.get(w, 0) + 1
        old = max((w for w in n if w not in WORDS and n[w] <= 14), key=lambda w: (n[w], w))
        out.append((path, text, old, old + "_new", re.sub(r"\b%s\b" % re.escape(old), old + "_new", text)))
    return out


def same_text(answer, want):
    """the share of the wanted lines that came back in their places; 1.0 only when all is the same"""
    m = re.search(r"```[^\n]*\n(.*)\n[ \t]*```", answer, re.S)
    got = [x.rstrip() for x in (m[1] if m else answer).strip("\n").split("\n")]
    want = [x.rstrip() for x in want.split("\n")]
    if got and want:       # leading blanks of the first line are often lost
        got[0], want[0] = got[0].lstrip(), want[0].lstrip()
    return 1.0 if got == want else min(0.999, sum(a == b for a, b in zip(got, want)) / max(len(got), len(want)))


def last_number(text):
    v = re.findall(r"-?\d+", re.sub(r"(?<=\d)[,   ](?=\d{3}(?!\d))", "", text))
    return int(v[-1]) if v else None


def run(server, records, right, at_once=4):
    """server.ask as in compare.py; {kind: {"right": n, "of": n, "wrong": [...]}}"""
    jobs = []
    for text, want in sums():
        jobs.append(("arithmetic", text, "Calculate %s. Answer with the number only." % text, lambda t, want=want: last_number(t) == want))
    for path, text, old, new, want in edits():
        ask = ("```\n%s\n```\n\nGive this text back whole and unchanged, in one code block, with one change: replace the name `%s` with `%s` "
               "everywhere it stands as a whole word, also in comments and strings." % (text, old, new))
        jobs.append(("edit", path, ask, lambda t, want=want: same_text(t, want) == 1.0))
    for q, want in FACTS:
        jobs.append(("facts", q, q + (" Answer briefly." if q.isascii() else " \u041e\u0442\u0432\u0435\u0442\u044c \u043a\u0440\u0430\u0442\u043a\u043e."), lambda t, want=want: bool(re.search(want, t.lower()))))
    for i in range(8):
        text, ask, codes, picks = records(random.Random(700 + i), 415)
        jobs.append(("records", "text %d" % (i + 1), text + ask(picks), lambda t, c=codes, p=picks: right(t, c, p)))
    t0, out = time.time(), {}
    with ThreadPoolExecutor(at_once) as ex:
        answers = list(ex.map(lambda j: server.ask(j[2], 8000), jobs))
    for (kind, name, _, good), a in zip(jobs, answers):
        o = out.setdefault(kind, {"right": 0, "of": 0, "wrong": []})
        o["of"] += 1
        if "error" not in a and good(a["text"]):
            o["right"] += 1
        else:
            o["wrong"].append({"task": name, "answer": a.get("error") or a["text"][-1500:]})
    out["seconds"] = time.time() - t0
    return out


def selftest():
    for path, text, old, new, want in edits():
        assert text != want and same_text("```cpp\n%s\n```" % want, want) == 1.0 and same_text(text, want) < 1.0, path
        print("%-30s %d lines, %s -> %s, %d times" % (path, len(text.split("\n")), old, new, len(re.findall(r"\b%s\b" % old, text))))
    assert last_number("The result is **1,234**") == 1234 and last_number("= -56.") == -56 and last_number("12 345") == 12345
    assert all(isinstance(v, int) for _, v in sums())
    print("ok: %d sums, %d facts" % (len(sums()), len(FACTS)))


if __name__ == "__main__":
    if sys.argv[1:] != ["selftest"]:
        sys.exit(__doc__)
    selftest()
