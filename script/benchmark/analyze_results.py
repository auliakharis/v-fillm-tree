"""
Failure breakdown for run_llm_eval_api_call.py results.

    python script/benchmark/analyze_results.py                       # every output_llm/full/<dataset>/eval_results_*.json
    python script/benchmark/analyze_results.py path/a.json path/b.json
    python script/benchmark/analyze_results.py output_llm/full_random/*/eval_results_*.json   # random-tree questions

Conditions: single-named, single-expanded, mt-named, mt-expanded (single-random, mt-random for random-tree questions). Per model x dataset x condition it reports
accuracy, accuracy by question pattern, an error-type split of the wrong answers, where multi-turn chains first
go wrong, and on counterfactual data how often the answer matches the REAL company's value (memory).
"""
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOL = 0.01


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def error_type(pred, truth) -> str:
    """Why a wrong answer is wrong, judged from the numbers alone."""
    p, t = num(pred), num(truth)
    if p is None:
        return "no number"
    if t is None or t == 0:
        return "other"
    if p != 0 and abs(-p - t) <= TOL * abs(t):
        return "sign flipped"
    if p != 0:
        ratio = abs(p / t)
        k = round(math.log10(ratio))
        if k != 0 and abs(ratio / 10 ** k - 1) <= TOL:
            return f"scale x10^{k}"  # unit slip: thousands vs millions, % vs decimal, ...
    if abs(p - t) <= 0.10 * abs(t):
        return "close (1-10% off)"
    return "wrong value"


def load(paths):
    """-> list of (dataset, model, result-dict); dataset taken from the folder name."""
    rows = []
    for path in paths:
        dataset = Path(path).parent.name
        for model, res in json.load(open(path)).items():
            for source in ("single", "90q", "mt"):
                for r in res.get(source, []):
                    if not r.get("skip"):
                        rows.append((dataset, model.split("/")[-1], {**r, "source": "single" if source == "90q" else source}))
    return rows


def pct(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def main():
    paths = sys.argv[1:] or sorted(glob.glob(str(REPO / "output_llm/full/*/eval_results_*.json")))
    rows = load(paths)
    by = defaultdict(list)
    for ds, model, r in rows:
        by[(model, ds, f"{r['source']}-{r.get('style', '?')}")].append(r)

    models = sorted({k[0] for k in by})
    datasets = [d for d in ("real", "counterfactual", "synthetic") if any(k[1] == d for k in by)]
    order = [f"{src}-{st}" for src in ("single", "mt") for st in ("named", "expanded", "random")]
    present = {k[2] for k in by}
    conds = [c for c in order if c in present] + sorted(present - set(order))

    print("## Accuracy (final answer within 1%)\n")
    print("| model | dataset | " + " | ".join(conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    for m in models:
        for ds in datasets:
            cells = []
            for c in conds:
                rs = by.get((m, ds, c), [])
                cells.append(pct(sum(r["correct"] for r in rs), len(rs)))
            print(f"| {m} | {ds} | " + " | ".join(cells) + " |")

    print("\n## Accuracy by question pattern (all datasets, both styles)\n")
    pats = sorted({r.get("pattern") for _, _, r in rows if r.get("pattern")})
    print("| model | condition | " + " | ".join(pats) + " |")
    print("|---|---|" + "---|" * len(pats))
    for m in models:
        for src in ("single", "mt"):
            cells = []
            for p in pats:
                rs = [r for ds, mm, r in rows if mm == m and r["source"] == src and r.get("pattern") == p]
                cells.append(pct(sum(r["correct"] for r in rs), len(rs)))
            print(f"| {m} | {src} | " + " | ".join(cells) + " |")

    print("\n## Accuracy by expression depth (all datasets)\n")
    print("Depth of the bound expression tree, named concepts counted expanded. Multi-turn rows use the depth of the "
          "original question, not the number of turns.\n")
    bins = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 99)]
    label = lambda lo, hi: f"{lo}+" if hi == 99 else f"{lo}-{hi}"
    depth_of = lambda r: int(r["depth"]) if r.get("depth") is not None else None
    used = [b for b in bins if any(b[0] <= (depth_of(r) or -1) <= b[1] for _, _, r in rows)]
    print("| model | condition | " + " | ".join(f"depth {label(*b)}" for b in used) + " |")
    print("|---|---|" + "---|" * len(used))
    for m in models:
        for c in conds:
            rs = [r for (mm, _, cc), lst in by.items() if mm == m and cc == c for r in lst]
            if not rs:
                continue
            cells = []
            for lo, hi in used:
                sel = [r for r in rs if depth_of(r) is not None and lo <= depth_of(r) <= hi]
                cells.append(pct(sum(r["correct"] for r in sel), len(sel)))
            print(f"| {m} | {c} | " + " | ".join(cells) + " |")

    print("\n## Error types of wrong answers\n")
    for m in models:
        for src in ("single", "mt"):
            wrong = [r for ds, mm, r in rows if mm == m and r["source"] == src and not r["correct"]]
            kinds = Counter(error_type(r.get("predicted"), r.get("ground_truth")) for r in wrong)
            print(f"- {m} / {src} ({len(wrong)} wrong): " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))

    print("\n## Multi-turn: where chains first go wrong\n")
    for m in models:
        mt = [r for ds, mm, r in rows if mm == m and r["source"] == "mt" and r.get("num_turns", 1) > 1]
        failed = [r for r in mt if not r["correct"]]
        recovered = [r for r in mt if r["correct"] and r.get("first_failure_depth") is not None]
        pos = Counter()
        for r in failed:
            ff, n = r.get("first_failure_depth"), r["num_turns"]
            if ff is None:
                pos["never wrong mid-chain, final wrong"] += 1
                continue
            frac = int(ff) / n
            pos["first 25%" if frac <= .25 else "25-50%" if frac <= .5 else "50-75%" if frac <= .75 else "last 25%"] += 1
        print(f"- {m}: {len(failed)} of {len(mt)} chains wrong; first error at "
              + ", ".join(f"{k} {v}" for k, v in sorted(pos.items()))
              + f"; recovered (wrong mid-chain, right at the end): {len(recovered)}")

    if "counterfactual" in datasets:
        print("\n## Counterfactual: answers that match the REAL company's value (memory instead of the sheet)\n")
        for m in models:
            for src in ("single", "mt"):
                rs = [r for ds, mm, r in rows if mm == m and ds == "counterfactual" and r["source"] == src]
                wrong = [r for r in rs if not r["correct"]]
                mem = [r for r in wrong if r.get("matches_reference")]
                print(f"- {m} / {src}: {len(mem)} of {len(wrong)} wrong answers equal the real-data answer")


if __name__ == "__main__":
    main()
