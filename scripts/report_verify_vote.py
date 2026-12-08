"""
Report for the verify-then-vote Adjudicator behind the agreement gate (notebook 06).

Input: the files written by scripts/verify_then_vote.py, one per setting (pages / crops / text).
Optionally the old gated visual Adjudicator files (run_cdc.py --mode visual_adj) for comparison.

Selection rule on questions where the sampled answers disagree:
    score(c) = log P(Yes | evidence, c) + lambda * log(vote share of c)
lambda = 0 trusts only the verifier, lambda -> infinity is the majority vote.

Honest tuning: lambda is chosen on the DEV questions only (the first 200, file --dev_source) and the
same lambda is reported on the TEST questions (the new ones). The full lambda sweep is printed too,
so a reader can see that the chosen value is not cherry-picked on the test set.

Compared on identical questions, sampled answers and scoring:
    B1  DocLens (always the text-only Adjudicator)
    B2  majority vote (no Adjudicator)
    O1  agreement gate + text-only Adjudicator
    OV  agreement gate + visual Adjudicator (old, picks from the list)  [if --old_visual given]
    VV  agreement gate + verify-then-vote (this work), per setting
    pass@k  upper bound: some sampled answer is correct

    python scripts/report_verify_vote.py vtv_pages.jsonl vtv_crops.jsonl vtv_text.jsonl \
        --old_visual extra_visual_adj_p*.jsonl --out vtv_report.md --json vtv_summary.json
"""

import argparse
import ast
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CORRECT_AT = 0.5
LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, math.inf]
NAMES = {"pages": "full pages", "crops": "Lens crops + text", "text": "text only (ablation)"}


def qkey(r):
    return f"{r['doc_id']}||{r['question']}||{r.get('answer', '')}"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def read(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def choose(rec, lam):
    """Index of the selected group (groups are ordered most voted first = majority at 0)."""
    gs = rec["groups"]
    if not rec.get("verified") or len(gs) <= 1:
        return 0
    if math.isinf(lam):
        return 0
    best, arg = -math.inf, 0
    for i, g in enumerate(gs):
        p = min(max(num(g.get("p_yes")), 1e-6), 1 - 1e-6)
        s = math.log(p) + lam * math.log(g["share"])
        if s > best + 1e-12:
            best, arg = s, i
    return arg


def vv_score(rec, lam):
    gs = rec["groups"]
    return num(gs[choose(rec, lam)]["score"]) if gs else 0.0


def baseline_rows(recs):
    rows = {}
    for r in recs:
        gs = r["groups"]
        unanimous = len(gs) <= 1
        base, b1t = num(r["base_tokens"]), num(r["b1_tokens"])
        maj = num(gs[0]["score"]) if gs else 0.0
        try:
            src = ast.literal_eval(r.get("evidence_sources") or "[]")
        except (ValueError, SyntaxError):
            src = []
        rows[qkey(r)] = {
            "dev": r["_dev"], "unanimous": unanimous,
            "B1": num(r["b1_score"]), "B2": maj, "O1": maj if unanimous else num(r["b1_score"]),
            "pass": num(r["pass_at_k"]),
            "tok_B1": b1t, "tok_B2": base, "tok_O1": base if unanimous else b1t,
            "sources": src or ["No evidence (unanswerable)"],
            "unanswerable": str(r.get("answer", "")).strip().lower() == "not answerable",
        }
    return rows


def bootstrap(a, b, n=10_000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1) * 100
    return (a.mean() - b.mean()) * 100, np.percentile(d, 2.5), np.percentile(d, 97.5)


def mcnemar(a, b):
    """Exact two-sided McNemar test on correct/incorrect (score >= 0.5)."""
    f = sum(x >= CORRECT_AT and y < CORRECT_AT for x, y in zip(a, b))   # a right, b wrong
    g = sum(x < CORRECT_AT and y >= CORRECT_AT for x, y in zip(a, b))   # a wrong, b right
    n = f + g
    if n == 0:
        return f, g, 1.0
    k = min(f, g)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return f, g, min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vtv", nargs="+", help="verify_then_vote.py output files (any settings)")
    ap.add_argument("--old_visual", nargs="*", default=[], help="visual_adj result files (old visual Adjudicator)")
    ap.add_argument("--dev_source", default="qwen_doclens_original.jsonl",
                    help="DocLens file name whose questions form the DEV split (lambda is tuned there)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    by_setting = defaultdict(dict)
    for r in read(a.vtv):
        r["_dev"] = r.get("source_file") == a.dev_source
        by_setting[r["setting"]][qkey(r)] = r
    settings = [s for s in ("pages", "crops", "text") if s in by_setting]
    # a setting that is still running would shrink the common question set: leave it out until it is done
    most = max(len(by_setting[s]) for s in settings)
    for s in list(settings):
        if len(by_setting[s]) < 0.95 * most:
            print(f"note: setting '{s}' has only {len(by_setting[s])} of {most} questions; left out of this report")
            settings.remove(s)
            del by_setting[s]
    # only questions every setting has finished, so all rows compare identical questions
    keys = set.intersection(*(set(v) for v in by_setting.values()))
    old = {qkey(r): r for r in read(a.old_visual) if "final_score" in r and "cdc_error" not in r}
    if old:
        covered = keys & set(old)
        if covered:
            print(f"old visual Adjudicator available on {len(covered)} of {len(keys)} questions "
                  f"(its row uses only those)")
    ref = by_setting[settings[0]]
    rows = baseline_rows([ref[k] for k in keys])
    L, summary = [], {"splits": {}, "lambda": {}, "sweep": {}}

    # ---- lambda: chosen on DEV ----
    L += ["# Agreement gate + verify-then-vote Adjudicator", ""]
    dev_keys = [k for k in keys if rows[k]["dev"]]
    test_keys = [k for k in keys if not rows[k]["dev"]]
    L.append(f"{len(keys)} questions: DEV {len(dev_keys)} (lambda tuned here), TEST {len(test_keys)} (reported).")
    L.append("")
    L += ["## lambda sweep (accuracy, %)", "", "| Setting | split | " + " | ".join(
        "inf" if math.isinf(l) else f"{l:g}" for l in LAMBDAS) + " |", "|---|---|" + "---|" * len(LAMBDAS)]
    chosen = {}
    for s in settings:
        recs = by_setting[s]
        sweep = {}
        for split, ks in (("DEV", dev_keys), ("TEST", test_keys)):
            if not ks:
                continue
            accs = [100 * np.mean([vv_score(recs[k], l) for k in ks]) for l in LAMBDAS]
            sweep[split] = accs
            L.append(f"| {NAMES[s]} | {split} | " + " | ".join(f"{x:.1f}" for x in accs) + " |")
        dev_acc = sweep.get("DEV") or sweep.get("TEST")
        # best DEV accuracy; ties -> the larger lambda (closer to the majority vote, the safer choice)
        best = max(range(len(LAMBDAS)), key=lambda i: (round(dev_acc[i], 6), i))
        chosen[s] = LAMBDAS[best]
        summary["lambda"][s] = None if math.isinf(chosen[s]) else chosen[s]
        summary["sweep"][s] = {sp: v for sp, v in sweep.items()}
    L += ["", "Chosen on DEV: " + ", ".join(
        f"{NAMES[s]} lambda = {'inf' if math.isinf(chosen[s]) else f'{chosen[s]:g}'}" for s in settings), ""]

    for s in settings:
        for k in keys:
            rec = by_setting[s][k]
            rows[k][f"VV_{s}"] = vv_score(rec, chosen[s])
            rows[k][f"VV0_{s}"] = vv_score(rec, 0.0)
            rows[k][f"tok_VV_{s}"] = num(rec["base_tokens"]) + num(rec.get("verifier_tokens"))
            rows[k][f"calls_VV_{s}"] = num(rec.get("verifier_calls"))
        for k in keys:
            if k in old:
                rows[k]["OV"] = num(old[k]["final_score"])
                rows[k]["tok_OV"] = num(old[k].get("final_tokens"))

    methods = [("B1", "B1: DocLens (always text-only Adjudicator)"), ("B2", "B2: majority vote"),
               ("O1", "agreement gate + text-only Adjudicator")]
    if old:
        methods.append(("OV", "agreement gate + visual Adjudicator (old: picks from the list)"))
    for s in settings:
        methods.append((f"VV_{s}", f"**agreement gate + verify-then-vote, {NAMES[s]} (ours)**"))

    for split, ks in (("TEST", test_keys), ("DEV", dev_keys), ("ALL", list(keys))):
        if not ks:
            continue
        rs = [rows[k] for k in ks]
        dis = [r for r in rs if not r["unanimous"]]
        L += [f"## {split}: {len(rs)} questions ({len(dis)} with disagreeing answers)", "",
              "| Method | Accuracy | Disagreeing q. | Tokens / question | Tokens vs B1 |", "|---|---|---|---|---|"]
        summ = {}
        for m, name in methods:
            have = [r for r in rs if m in r]
            if not have:
                continue
            acc = 100 * np.mean([r[m] for r in have])
            dacc = 100 * np.mean([r[m] for r in dis if m in r]) if dis else float("nan")
            tk = f"tok_{m}"
            t = np.mean([r[tk] for r in have]) if all(tk in r for r in have) else float("nan")
            note = f" (n = {len(have)})" if len(have) != len(rs) else ""
            tb1_m = np.mean([r["tok_B1"] for r in have])   # same questions as this row
            L.append(f"| {name}{note} | {acc:.1f} | {dacc:.1f} | {t:,.0f} | {100 * (t - tb1_m) / tb1_m:+.1f}% |")
            summ[m] = {"acc": acc, "acc_disagree": dacc, "tokens": t, "n": len(have)}
        L.append(f"| pass@k (upper bound) | {100 * np.mean([r['pass'] for r in rs]):.1f} | "
                 f"{100 * np.mean([r['pass'] for r in dis]):.1f} | | |")
        L.append("")
        for s in settings:
            m = f"VV_{s}"
            for other in ("B1", "O1"):
                d, lo, hi = bootstrap([r[m] for r in rs], [r[other] for r in rs])
                f, g, p = mcnemar([r[m] for r in rs], [r[other] for r in rs])
                L.append(f"- {NAMES[s]} vs {other}: {d:+.1f} points (bootstrap 95% CI {lo:+.1f} to {hi:+.1f}); "
                         f"fixed {f}, broke {g}, McNemar p = {p:.3f}")
                summ[f"{m}_vs_{other}"] = {"diff": d, "lo": lo, "hi": hi, "fixed": f, "broke": g, "p": p}
            d0 = 100 * np.mean([r[f"VV0_{s}"] for r in rs])
            L.append(f"- {NAMES[s]} with lambda = 0 (verifier only, no vote prior): {d0:.1f}")
        L.append("")
        summary["splits"][split] = summ

    # by evidence source on TEST (or ALL when there is no test split yet)
    ks = test_keys or list(keys)
    rs = [rows[k] for k in ks]
    cats = sorted({c for r in rs for c in r["sources"]})
    head = "| Evidence source | n | B1 | " + " | ".join(NAMES[s] for s in settings) + " |"
    L += [f"## By evidence source ({'TEST' if test_keys else 'ALL'})", "", head, "|---|---|---|" + "---|" * len(settings)]
    groups = [(c, [r for r in rs if c in r["sources"]]) for c in cats]
    groups += [("Unanswerable", [r for r in rs if r["unanswerable"]]),
               ("Answerable", [r for r in rs if not r["unanswerable"]])]
    summary["by_source"] = {}
    for c, g in groups:
        if not g:
            continue
        vals = [100 * np.mean([r[f"VV_{s}"] for r in g]) for s in settings]
        L.append(f"| {c} | {len(g)} | {100 * np.mean([r['B1'] for r in g]):.1f} | " +
                 " | ".join(f"{v:.1f}" for v in vals) + " |")
        summary["by_source"][c] = {"n": len(g), "B1": 100 * np.mean([r["B1"] for r in g]),
                                   **{s: v for s, v in zip(settings, vals)}}

    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
