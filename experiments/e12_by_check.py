"""BH vs Benjamini-Yekutieli on the committed E12 per-environment p-values (d = 10).

Post hoc sensitivity check added at revision; not pre-registered. Reads only committed
JSON in results/e12_standard_tests/<dataset>/seed<k>_d10.json and recomputes, per test and
seed, the BH and BY selections over the retained environments (real perturbations plus the
50 pure-control pseudo-environments, as in the paper's Table 3), and the empirical size of
the unadjusted held-out gate p-values on the pure-control pseudo-environments.

Usage: python experiments/e12_by_check.py [--out results/e12_by_check/summary.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("k562", "rpe1", "norman")
TESTS = ("T0h", "T0i", "T1", "T2", "T3")


def step_up(p, q, by=False):
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    c = np.sum(1.0 / np.arange(1, m + 1)) if by else 1.0
    order = np.argsort(p, kind="stable")
    ok = p[order] <= q * np.arange(1, m + 1) / (m * c)
    sel = np.zeros(m, bool)
    if ok.any():
        sel[order[: np.max(np.nonzero(ok)[0]) + 1]] = True
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/e12_by_check/summary.json"))
    args = ap.parse_args()
    out = {"note": "post hoc, not pre-registered; recomputed from committed E12 p-values", "d": 10}
    for ds in DATASETS:
        rows, fake_p = [], []
        for seed in (0, 1, 2):
            r = json.loads((ROOT / f"results/e12_standard_tests/{ds}/seed{seed}_d10.json").read_text())["results"]
            envs = [e for e in r["environments"] if not e["excluded"]]
            fake = np.array([e["is_fake"] for e in envs])
            fake_p += [e["T0h"]["p"] for e in envs if e["is_fake"]]
            rec = {"seed": seed, "q": r["q"], "n_real": int((~fake).sum()), "n_fake": int(fake.sum())}
            for t in TESTS:
                p = [e[t]["p"] for e in envs]
                for name, by in (("BH", False), ("BY", True)):
                    s = step_up(p, r["q"], by)
                    rec[f"{t}_{name}"] = {"real": int(s[~fake].sum()), "fake": int(s[fake].sum())}
            rows.append(rec)
        fp = np.asarray(fake_p)
        out[ds] = {"per_seed": rows,
                   "T0h_fake_size": {"n": int(fp.size),
                                     "alpha_0.05": float(np.mean(fp <= 0.05)),
                                     "alpha_0.01": float(np.mean(fp <= 0.01))}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    for ds in DATASETS:
        o = out[ds]
        for t in ("T0h", "T1"):
            print(ds, t, "BH", [r[f"{t}_BH"]["real"] for r in o["per_seed"]],
                  "BY", [r[f"{t}_BY"]["real"] for r in o["per_seed"]],
                  "BY fakes", [r[f"{t}_BY"]["fake"] for r in o["per_seed"]])
        print(ds, "T0h fake size", o["T0h_fake_size"])


if __name__ == "__main__":
    main()
