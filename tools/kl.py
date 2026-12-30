#!/usr/bin/env python3
"""kl.py - what Nibbler's savings cost in accuracy, on this card: the probability of every next token with and without them.

1. The reference: Nibbler without any saving of its own (the checkpoint as it is: experts NVFP4, everything else BF16), over the
   quality gate's texts (tests/gate: 35 documents, 34,860 positions of chat, code, copying and agent traffic).
2. The same texts with the server's savings, and with one weight changed by its last bit: what rounding alone does.
   "experts fixed": every position uses the experts the reference chose, so that only arithmetic differs. "free": as in use; there
   one last bit already sends some tokens to other experts, so compare it with the last-bit row, not with zero.
3. With --perplexity: llama.cpp reads Nibbler's own sources with the same checkpoint as GGUF, Nibbler reads the same tokens: the
   perplexity of both (lower is better) and how far they are from each other.

Qwen's original BF16 model is not part of this: these numbers are the cost of the savings, not of the 4-bit checkpoint itself.
"""
import argparse, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
here = os.path.dirname(os.path.abspath(__file__))
SERVED = "gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8,dense_w4"     # core.h kStageServe
SETS = ("chat", "score", "copy", "agent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="gate_run"); ap.add_argument("--out", required=True)
    ap.add_argument("--logs", required=True); ap.add_argument("--perplexity"); ap.add_argument("--gguf")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(here, "gate"))
    import numpy as np
    import compare as gate
    os.makedirs(args.out, exist_ok=True)
    failed = []

    def gate_run(name, *opt, **env):
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        e = {k: v for k, v in os.environ.items() if not k.startswith(("NIBBLER_STAGE", "NIBBLER_KV8", "NIBBLER_SCORE", "NIBBLER_GATE"))}
        with open(os.path.join(args.logs, "kl-%s.log" % name), "w") as log:
            code = subprocess.run([args.bin, d, *opt], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=dict(e, **env)).returncode
        print("%-16s %s, %.0f s" % (name, "ok" if code == 0 else "FAIL (exit %d), see kl-%s.log" % (code, name), time.time() - t0), flush=True)
        if code:
            failed.append(name)
        return None if code else d

    def load(d):
        return [x for s in SETS for x in gate.read(os.path.join(d, s + ".bin"))[1]]

    result = {}
    ref = gate_run("ref", "--stage", "1")
    if ref:
        F = load(ref)
        seen = np.concatenate(gate.first_seen(F))
        rows = [("last bit, experts fixed", ("null-fixed", "--null", "1", "--ref", ref, "--force", ref), {}),
                ("savings, experts fixed", ("served-fixed", "--stage", SERVED, "--ref", ref, "--force", ref), {}),
                ("last bit, free", ("null-free", "--null", "1", "--ref", ref), {}),
                ("savings, free", ("served-free", "--stage", SERVED, "--ref", ref), {}),
                ("savings, long prompts, free", ("prompt-free", "--stage", SERVED, "--ref", ref), {"NIBBLER_SCORE_FORM": "prompt"})]
        for title, opt, env in rows:
            d = gate_run(*opt, **env)
            if not d:
                continue
            D = gate.per_doc(F, load(d))
            col = lambda k: np.concatenate([x[k] for x in D])[seen]
            kl, ok, dn = col("kld"), col("valid"), col("dnll")
            sure = col("sure").astype(bool)
            result[title] = {"kl": float(kl.mean()), "median": float(np.median(kl)), "p99": float(np.percentile(kl, 99)), "same": float(col("agree").mean()),
                             "same_sure": float(col("agree")[sure].mean()), "dnll": float(dn[ok].mean()), "n": int(len(kl))}
        n = next(iter(result.values()), {}).get("n", 0)
        print("\nRESULT KL: against Nibbler without savings, %d positions\n%-30s%10s%10s%10s%14s%16s%12s" % (
            n, "", "mean KL", "median", "99 %", "same token", "same when sure", "log loss"))
        for title, r in result.items():
            print("%-30s%10.5f%10.5f%10.4f%13.2f%%%15.2f%%%+12.4f" % (title, r["kl"], r["median"], r["p99"], 100 * r["same"], 100 * r["same_sure"], r["dnll"]))
    if args.perplexity and args.gguf and os.path.exists(args.gguf):
        text, size = os.path.join(args.out, "code.txt"), 0
        src = os.path.join(here, "../src")
        with open(text, "wb") as f:
            for p in sorted(os.path.join(r, n) for r, _, ns in os.walk(src) for n in ns if n.endswith((".h", ".cpp", ".cu", ".cuh"))):
                if size > 460000:
                    break
                with open(p, "rb") as g:
                    size += f.write(g.read())
        base = os.path.join(args.out, "llama-code.kld")       # about 8 GB, written over by every run
        st = os.statvfs(args.out)
        have = os.path.getsize(base) if os.path.exists(base) else 0
        if st.f_bavail * st.f_frsize + have < 12e9:
            print("SKIP   perplexity against llama.cpp: 12 GB free needed in %s" % args.out)
        else:
            with open(os.path.join(args.logs, "kl-llama.log"), "w") as log:
                code = subprocess.run([args.perplexity, "-m", args.gguf, "-f", text, "-c", "4096", "--chunks", "8", "-fa", "on", "-ngl", "99",
                                       "--kl-divergence-base", base], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
            print("%-16s %s" % ("llama.cpp", "ok" if code == 0 else "FAIL (exit %d), see kl-llama.log" % code), flush=True)
            if code:
                failed.append("llama.cpp")
            else:
                sys.path.insert(0, os.path.join(here, "kld"))
                import kld
                kld.write_ref(base, os.path.join(args.out, "llama-ref"), "code", None)
                print("\nRESULT perplexity on Nibbler's sources, the same checkpoint and the same tokens (lower is better)")
                for title, stage in (("Nibbler without savings", "1"), ("Nibbler as served", SERVED)):
                    d = gate_run("code-" + ("plain" if stage == "1" else "served"), "--set", "code", "--ref", os.path.join(args.out, "llama-ref"), "--stage", stage)
                    if d:
                        r = result["code, " + title] = kld.stats(base, os.path.join(d, "code.bin"))
                        print("llama.cpp %.4f   %s %.4f   KL between them %.5f, same token %.2f %%" % (r["ppl_ref"], title, r["ppl"], r["kld_mean"], 100 * r["same_top"]))
    with open(os.path.join(args.logs, "kl.json"), "w") as f:
        json.dump(result, f, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
