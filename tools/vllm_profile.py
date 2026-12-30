#!/usr/bin/env python3
"""vllm_profile.py - where vLLM's time goes on Qwen4: the kernels of reading and of writing, by name (tools/cmp170hx.sh why).

  <venv>/bin/python tools/vllm_profile.py <model folder> <folder for the traces>

Without drafts, one request at a time: 1. the speed of reading 8K and 32K tokens, unprofiled; 2. the PyTorch profiler over a read of
8K tokens, then over 32 written tokens after it. The sums by kernel go to stdout, the traces are deleted by the caller.
"""
import collections, glob, gzip, json, os, random, re, sys, time


def short(name):
    """a C++ kernel's name without its arguments and most of its template"""
    name = re.sub(r"^(void|static void) ", "", name)
    return re.sub(r"\s+", " ", name.split("(")[0])[:110]


def kernels(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8", errors="replace") as f:
        t = json.load(f)
    by, first, last = collections.defaultdict(lambda: [0.0, 0]), None, None
    for e in t.get("traceEvents", []):
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            k = by[short(e["name"])]
            k[0] += e["dur"] / 1e3
            k[1] += 1
            first = e["ts"] if first is None else min(first, e["ts"])
            last = max(last or 0, e["ts"] + e["dur"])
    return by, ((last - first) / 1e3 if first is not None else 0.0)


def show(title, path, tokens):
    by, span = kernels(path)
    busy = sum(v[0] for v in by.values())
    print("\nvLLM %s: %d tokens, the card worked %.1f ms of %.1f ms, %d launches" % (title, tokens, busy, span, sum(v[1] for v in by.values())))
    for name, (ms, n) in sorted(by.items(), key=lambda x: -x[1][0])[:45]:
        print("  %8.2f ms %5.1f %%  %6d x %8.1f us  %s" % (ms, 100 * ms / max(busy, 1e-9), n, 1000 * ms / n, name))
    sys.stdout.flush()


def main():
    model, out = sys.argv[1:3]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stress
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, trust_remote_code=True, max_model_len=40960, max_num_seqs=4, gpu_memory_utilization=0.92, enable_prefix_caching=False,
              max_num_batched_tokens=2048, language_model_only=True, profiler_config={"profiler": "torch", "torch_profiler_dir": out})
    rng, tok = random.Random(3), llm.get_tokenizer()

    def ids(n):      # records as in compare.py: random token ids would spread over the experts as no text does
        text = "".join(stress.record(rng.randrange(1, 900000), rng.randrange(10000, 100000)) for _ in range(n // 15 + 20))
        got = tok.encode(text)[:n]
        if len(got) < n:
            raise SystemExit("the text is too short: %d of %d tokens" % (len(got), n))
        return {"prompt_token_ids": got}

    def ask(n, write):
        t0 = time.time()
        llm.generate([ids(n)], SamplingParams(temperature=0, max_tokens=write, ignore_eos=True), use_tqdm=False)
        return time.time() - t0

    ask(8192, 8)      # compiles and allocates what the first use needs
    for n in (8192, 32768):
        s = [ask(n, 1) for _ in range(3)]
        print("vLLM reads %d tokens at %s tok/s" % (n, ", ".join("%.0f" % (n / x) for x in s)), flush=True)
    s = ask(64, 257) - ask(64, 1)
    print("vLLM writes at %.1f tok/s without drafts" % (256 / s), flush=True)
    for title, n, write, tokens in (("reads", 8192, 1, 8192), ("writes", 64, 33, 32)):
        before = set(glob.glob(os.path.join(out, "**/*.json*"), recursive=True))
        llm.start_profile()
        ask(n, write)
        llm.stop_profile()
        new = []
        for _ in range(60):      # the worker writes the file on its own time
            time.sleep(1)
            new = [p for p in glob.glob(os.path.join(out, "**/*.json*"), recursive=True) if p not in before]
            size = sum(os.path.getsize(p) for p in new)
            time.sleep(1)
            if new and size == sum(os.path.getsize(p) for p in new):
                break
        if not new:
            print("FAIL   no trace came for '%s'; in the folder: %s" % (title, os.listdir(out)))
            continue
        show(title, max(new, key=os.path.getsize), tokens)


if __name__ == "__main__":
    main()
