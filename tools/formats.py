#!/usr/bin/env python3
"""formats.py - is it worth keeping weights in NVFP4 on a card without FP4 instructions? The server's speed with its dense
matrices in three formats, everything else the same. tools/cmp170hx.sh formats runs it.

  nvfp4   as served: 77 dense matrices NVFP4, 70 in 8 bits
  int8    those matrices in 8 bits (K8)
  bf16    the gdn, attention and shared-expert matrices as stored, BF16

The routed experts are NVFP4 in all three: as BF16 they take 64.4 GB and do not fit. Each format is started twice, in the
order 1 2 3 3 2 1, so that a card that warms up favours none. Different formats round differently, so the texts and the
drafts kept may differ: compare the milliseconds per round, and the tokens per round with it.
"""
import argparse, os, signal, subprocess, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stress

COMMON = "hc,head,moe_y"
FORMATS = [("nvfp4", COMMON + ",gdn,attn_q,attn_k,attn_o,shared,dense_a8,dense_w4"),
           ("int8", COMMON + ",gdn,attn_q,attn_k,attn_o,shared,dense_a8"),
           ("bf16", COMMON)]
PROMPTS = [("code", "Write a C++ function that merges two sorted std::vector<int> into one, with a short test in main()."),
           ("prose", "Write an essay of about 600 words on the history of lighthouses."),
           ("russian", "\u041e\u0431\u044a\u044f\u0441\u043d\u0438 \u043f\u043e\u0434\u0440\u043e\u0431\u043d\u043e, \u043f\u0440\u0438\u043c\u0435\u0440\u043d\u043e \u0432 400 \u0441\u043b\u043e\u0432\u0430\u0445, \u043a\u0430\u043a \u0432\u0435\u0440\u0442\u043e\u043b\u0451\u0442 \u0434\u0435\u0440\u0436\u0438\u0442\u0441\u044f \u0432 \u0432\u043e\u0437\u0434\u0443\u0445\u0435.")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--models", required=True); ap.add_argument("--model-dir")
    ap.add_argument("--logs", required=True); ap.add_argument("--port", type=int, default=8095)
    args = ap.parse_args()
    args.ctx, args.slots = 65536, 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the server is stopped too
    os.makedirs(args.logs, exist_ok=True)
    used = stress.smi(["memory.used"])
    if used and (stress.num(used[0]) or 0) > 3000:
        print("FAIL   %s MiB of the card are in use: stop the other server first" % used[0])
        return 1
    for k in ("NIBBLER_STAGE", "NIBBLER_KV8"):
        os.environ.pop(k, None)
    got, bad = {}, 0
    for turn, (name, groups) in enumerate(FORMATS + FORMATS[::-1]):
        print("\n== %s, start %d of 6" % (name, turn + 1), flush=True)
        os.environ["NIBBLER_STAGE2"] = groups
        path = os.path.join(args.logs, "nibbler-formats-%s.log" % name)
        with open(path, "w") as log:
            server = stress.start_server(args, log)
            if not server:
                print("FAIL   %s: the server did not come up, see %s" % (name, path))
                bad += 1
                continue
            try:
                client = stress.Client("http://127.0.0.1:%d" % args.port, "")
                stress.Task("warm", "Say hello.", [], 200).ask(client)
                for kind, text in PROMPTS:
                    a = stress.Task(kind, text, [], 1500).ask(client)
                    t = a.timings
                    rounds = (t.get("predicted_n") or 0) - (t.get("draft_n_accepted") or 0)
                    if a.error or rounds < 1 or not t.get("predicted_ms"):
                        print("FAIL   %s, %s: %s" % (name, kind, a.error or "no timings"))
                        bad += 1
                        continue
                    r = (t["predicted_per_second"], t["predicted_ms"] / rounds, t["predicted_n"] / rounds)
                    got.setdefault((name, kind), []).append(r)
                    print("  %-8s %4d tokens, %6.1f tok/s, %6.2f ms per round, %.2f tokens per round" % ((kind, t["predicted_n"]) + r), flush=True)
            finally:
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(60)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("precision:"):
                    print("  " + line.strip()[:200])
    print("\nRESULT means of two starts: tok/s | ms per round | tokens per round (the two starts' ms per round)")
    for kind, _ in PROMPTS:
        for name, _ in FORMATS:
            v = got.get((name, kind))
            if v:
                m = [sum(x[i] for x in v) / len(v) for i in range(3)]
                print("  %-8s %-6s %7.1f | %6.2f | %5.2f   (%s)" % (kind, name, *m, ", ".join("%.2f" % x[1] for x in v)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
