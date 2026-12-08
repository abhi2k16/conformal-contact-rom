"""Experiment U: what an accepted reduced answer can still get wrong (manuscript Section 4.2.4).

The silent-failure label concerns the energy error only. An accepted answer (``e <= eps`` for most of them, by the
class-conditional rule) can still penetrate the obstacle or carry inaccurate contact forces. Per in-range pool query,
``scripts/run_repaired_bound.py`` records, for the raw lifted answer ``(u~, lam~)``:
  * ``pen_rel``: largest penetration ``max(c - B u~)_+`` relative to the largest obstacle offset ``max |c|``;
  * ``lam_err``: ``||lam~ - lam||_2 / ||lam||_2`` with the full-order multiplier ``lam`` (NaN without contact);
  * ``force_err``: relative error of the total contact force ``sum(lam~)`` (NaN without contact).
This script draws ``N_SPLITS`` random calibration/test splits per replicate at the larger equal budget of experiment K
(``run_crossfit.BUDGETS``), applies ``cc(ALPHA)`` with ``eta`` and ``xconf(ALPHA)`` with the cross-fitted learned score
(the functions of ``run_crossfit.py``), and pools the three quantities over the accepted test queries of all splits.
    python scripts/run_accepted.py --problem block
Inputs: ``results/features/<problem>_seed<k>.npz`` and ``results/repaired/<problem>_seed<k>.npz``.
Writes ``results/accepted_<problem>.json``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse                                                                   # noqa: E402
import json                                                                       # noqa: E402
import logging                                                                    # noqa: E402

import numpy as np                                                                # noqa: E402

from contactscreen.config import FEATURE_DIR, PROBLEMS, RESULTS, SEEDS           # noqa: E402
from contactscreen.conformal import EPS, conformal_threshold, labels             # noqa: E402
from contactscreen.environment import environment_info                            # noqa: E402
from run_crossfit import BUDGETS, MODELS, xconf_flags                             # noqa: E402

log = logging.getLogger("run_accepted")

ALPHA = 0.10
N_SPLITS = 20
QUANTITIES = ("pen_rel", "lam_err", "force_err")
ZERO_FORCE = 1.0 - 1e-9        # multiplier error of one: no contact force where the full-order solution has contact
PENETRATION_TOL = 1e-8          # relative penetration counted as non-zero (rounding only below)
REPAIRED_DIR = RESULTS / "repaired"


def accepted_masks(X, lab, budget: int, rng) -> list:
    """Per split: ``(test indices, accepted by eta, accepted by xconf)``; non-converged answers are never accepted."""
    out = []
    for _ in range(N_SPLITS):
        perm = rng.permutation(len(lab.eta))
        cal, test = perm[:budget], perm[budget:]
        tau = conformal_threshold(lab.eta[cal][lab.silent[cal]], ALPHA)
        eta_flags = lab.eta[test] >= tau
        xc_flags, _ = xconf_flags(X, lab, cal, X[test], rng)[ALPHA]
        conv = lab.converged[test]
        out.append((test, conv & ~eta_flags, conv & ~xc_flags))
    return out


def summary(values: dict, err: np.ndarray) -> dict:
    """Quantiles of the three quantities over the accepted queries (pooled over splits and replicates)."""
    q = lambda v, p: float(np.nanquantile(v, p)) if np.isfinite(v).any() else None
    pen = values["pen_rel"]
    out = {"n_accepted": int(len(pen)), "share_penetrating": float(np.mean(pen > PENETRATION_TOL)) if len(pen) else None,
           "share_silent": float(np.mean(err > EPS)) if len(err) else None,
           "share_with_contact": float(np.mean(np.isfinite(values["lam_err"]))) if len(pen) else None,
           # lam~ = 0 although the full-order solution has contact gives a multiplier error of exactly one
           "share_no_contact_force": float(np.mean(values["lam_err"] >= ZERO_FORCE)) if len(pen) else None}
    for name in QUANTITIES:
        v = values[name]
        out[name] = {"median": q(v, 0.5), "q95": q(v, 0.95), "max": float(np.nanmax(v)) if np.isfinite(v).any() else None}
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problem", choices=sorted(PROBLEMS), required=True)
    args = parser.parse_args()
    budget = BUDGETS[args.problem][-1]
    seeds = sorted(int(p.stem.split("seed")[1]) for p in REPAIRED_DIR.glob(f"{args.problem}_seed*.npz"))
    if not seeds:
        raise FileNotFoundError(f"no repaired files for {args.problem}; run scripts/run_repaired_bound.py first")
    rng = np.random.default_rng(SEEDS["split"])
    pooled = {(r[0], rule): {**{k: [] for k in QUANTITIES}, "err": []} for r in MODELS[args.problem] for rule in ("eta", "xconf")}
    for seed in seeds:
        feat, rep = np.load(FEATURE_DIR / f"{args.problem}_seed{seed}.npz"), np.load(REPAIRED_DIR / f"{args.problem}_seed{seed}.npz")
        for (r,) in MODELS[args.problem]:
            g = lambda f: feat[f"pool|nmf|{r}|{f}"]
            if not np.allclose(g("err"), rep[f"{r}|err_raw"], rtol=1e-8, atol=1e-12):
                raise RuntimeError(f"seed {seed}, nmf {r}: feature and repaired pools are not aligned")
            lab = labels(g("eta"), g("err"), g("converged"))
            for test, acc_eta, acc_xc in accepted_masks(g("X"), lab, budget, rng):
                for rule, acc in (("eta", acc_eta), ("xconf", acc_xc)):
                    idx = test[acc]
                    for k in QUANTITIES:
                        pooled[(r, rule)][k].append(rep[f"{r}|{k}"][idx])
                    pooled[(r, rule)]["err"].append(g("err")[idx])
        log.info("seed %d processed", seed)
    cells = {}
    for (r, rule), v in pooled.items():
        values = {k: np.concatenate(v[k]) for k in QUANTITIES}
        cells.setdefault(f"nmf|{r}", {})[rule] = summary(values, np.concatenate(v["err"]))
    out = {"problem": args.problem, "n_replicates": len(seeds), "n_splits": N_SPLITS, "budget": budget, "alpha": ALPHA,
           "eps": EPS, "penetration_tol": PENETRATION_TOL, "seeds": SEEDS, "environment": environment_info(), "models": cells}
    path = RESULTS / f"accepted_{args.problem}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log.info("wrote %s", path)
    for name, rules in cells.items():
        for rule, c in rules.items():
            f = lambda d: "--" if d is None else f"{d:.3g}"
            print(f"{args.problem} {name} {rule:5s}: accepted {c['n_accepted']}, penetrating {f(c['share_penetrating'])}, "
                  f"pen median/q95/max {f(c['pen_rel']['median'])}/{f(c['pen_rel']['q95'])}/{f(c['pen_rel']['max'])}, "
                  f"lam err median/q95 {f(c['lam_err']['median'])}/{f(c['lam_err']['q95'])}, "
                  f"force err median/q95 {f(c['force_err']['median'])}/{f(c['force_err']['q95'])}")


if __name__ == "__main__":
    main()
