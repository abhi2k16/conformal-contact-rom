"""Experiment T2: the deterministic residual bound on a repaired (feasible) reduced answer (manuscript Section 4.2.5).

The raw lifted pair ``(u~, lam~)`` of experiment T is infeasible for almost every query with contact, so its bound is not
computable. This baseline first makes the pair feasible and then evaluates the same bound (``contactscreen.residuals``):
  * gap repair: every row of ``B`` selects one unknown with coefficient one, so penetration is removed by raising the
    constrained unknowns to the obstacle, ``u^_i = max(u~_i, c_i)`` at the constrained unknowns, ``u^ = u~`` elsewhere;
  * multiplier repair: ``lam^ = max(lam~, 0)`` (a projection onto the non-negative orthant; a no-op for NMF dual bases).
The repaired pair is feasible, so ``||u - u^||_K <= ||r^||_2 / sqrt(lambda_min(K)) + sqrt(g^ . lam^)`` with
``r^ = K u^ - f - B^T lam^``. The deterministic screen accepts the repaired answer ``u^`` if its relative bound is at most
``EPS``; it needs no calibration. For every in-range pool query the full-order solution is recomputed, so the true error
of the repaired answer, ``e^ = ||u - u^||_K / ||u||_K``, can be compared with the bound (a violation must never occur).
``lambda_min(K)`` is the verified floor of ``contactscreen.residuals.StiffnessFloor``. Also recorded per query: the bound
for the unrepaired displacement by the triangle inequality (``relbound_orig``), and what an accepted raw answer can still
get wrong (``pen_rel``, ``lam_err``, ``force_err``; summarised over accepted queries by ``scripts/run_accepted.py``).
Per replicate the reduced models are rebuilt exactly as in the audit (same seed; ``eta`` is checked against the audit).
    python scripts/run_repaired_bound.py --problem block
Writes ``results/repaired/<problem>_seed<k>.npz`` (per query; existing files are reused unless ``--overwrite``) and the
summary ``results/repaired_<problem>.json``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contactscreen.environment import environment_info, single_thread            # noqa: E402

single_thread()                                                                   # before NumPy is imported

import argparse                                                                   # noqa: E402
import json                                                                       # noqa: E402
import logging                                                                    # noqa: E402
import time                                                                       # noqa: E402

import numpy as np                                                                # noqa: E402

from contactscreen.audit import build_models, load_audit                         # noqa: E402
from contactscreen.config import PROBLEMS, RESULTS, SEEDS, audit_path, make_problem, make_settings   # noqa: E402
from contactscreen.conformal import EPS                                           # noqa: E402
from contactscreen.fom import FullOrderSolver, energy_error                       # noqa: E402
from contactscreen.residuals import FLOOR_MARGIN, StiffnessFloor, residual_bound                # noqa: E402
from contactscreen.rom import ReducedSolution, admissibility_indicator           # noqa: E402

log = logging.getLogger("run_repaired_bound")

REPAIRED_DIR = RESULTS / "repaired"
ETA_CHECK_TOL = 1e-8
FIELDS = ("err_raw", "err_repaired", "relbound", "absbound", "converged", "contact_free", "repair_share",
          "relbound_orig", "pen_rel", "lam_err", "force_err", "u_norm")
TINY = 1e-300


def parse_seeds(text: str) -> list:
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",")]


def check_selection(problem) -> np.ndarray:
    """Constrained unknown of every row of ``B``; fails unless each row selects one unknown with coefficient one."""
    B = problem.B.tocsr()
    if not (np.all(np.diff(B.indptr) == 1) and np.allclose(B.data, 1.0)):
        raise ValueError("the repair assumes that every row of B selects a single unknown with coefficient one")
    return B.indices


def repair(sol: ReducedSolution, dofs: np.ndarray, c: np.ndarray) -> tuple:
    """Feasible pair from the lifted answer: constrained unknowns raised to the obstacle, multipliers clipped at zero.
    Returns ``(repaired solution, share of constraints whose unknown was moved)``."""
    u = sol.u.copy()
    raised = u[dofs] < c
    u[dofs] = np.maximum(u[dofs], c)
    return ReducedSolution(u, np.maximum(sol.lam, 0.0), sol.converged, sol.seconds), float(raised.mean())


def bound_on_original(K, u_raw: np.ndarray, u_fixed: np.ndarray, abs_bound: float) -> float:
    """Relative bound for the unrepaired displacement by the triangle inequality,
    ``||u - u~||_K <= bound(u^) + ||u^ - u~||_K``, relative to ``||u||_K >= ||u~||_K - that``."""
    d = u_fixed - u_raw
    total = abs_bound + float(np.sqrt(max(d @ (K @ d), 0.0)))
    norm = float(np.sqrt(max(u_raw @ (K @ u_raw), 0.0)))
    return total / (norm - total) if norm > total else np.inf


def output_errors(red: ReducedSolution, fom, dofs: np.ndarray, c: np.ndarray) -> dict:
    """What an accepted raw answer can still get wrong: largest penetration relative to the largest obstacle offset
    (as in the manuscript's Fig. 1), relative multiplier error and relative error of the total contact force (NaN
    without contact)."""
    lam_ref, total_ref = np.linalg.norm(fom.lam), float(fom.lam.sum())
    return {"pen_rel": float(max((c - red.u[dofs]).max(), 0.0) / max(np.abs(c).max(), TINY)),
            "lam_err": float(np.linalg.norm(red.lam - fom.lam) / lam_ref) if lam_ref > 0 else np.nan,
            "force_err": abs(float(red.lam.sum()) - total_ref) / abs(total_ref) if total_ref != 0 else np.nan}


def replicate_arrays(problem, name: str, seed: int) -> dict:
    """Per-query arrays of one replicate for every NMF model (keys ``<r_lambda>|<field>``)."""
    audit_file = audit_path(name, seed)
    if not audit_file.exists():
        raise FileNotFoundError(f"{audit_file} missing; run scripts/generate_audits.py first")
    audit, settings = load_audit(audit_file), make_settings(name, seed)
    solver, floor, dofs = FullOrderSolver(problem), StiffnessFloor(problem), check_selection(problem)
    mus_train = problem.sample(np.random.default_rng(settings.seed), settings.n_train)
    models = {r: m for (kind, r), m in build_models(problem, solver, mus_train, settings).items() if kind == "nmf"}
    mus = audit.arrays["pool|mu"]
    out = {f"{r}|{f}": np.zeros(len(mus)) for r in models for f in FIELDS}
    eta = {r: np.zeros(len(mus)) for r in models}
    for i, mu in enumerate(mus):
        fom = solver.solve(mu)
        if not fom.converged:
            raise RuntimeError(f"full-order solve did not converge at query {i}")
        c = problem.offset(mu)
        u_norm = float(np.sqrt(fom.u @ (fom.K @ fom.u)))
        for r, model in models.items():
            red = model.solve(mu, fom.K)
            eta[r][i] = admissibility_indicator(problem, mu, red)[0]
            fixed, share = repair(red, dofs, c)
            b = residual_bound(problem, mu, fom.K, fixed, floor(mu))
            if not b.feasible:
                raise RuntimeError(f"repaired pair infeasible at query {i}, model nmf {r}")
            row = {"err_raw": energy_error(fom.K, fom.u, red.u), "err_repaired": energy_error(fom.K, fom.u, fixed.u),
                   "relbound": b.rel_bound, "absbound": b.abs_bound, "converged": float(red.converged),
                   "contact_free": float(len(fom.active) == 0), "repair_share": share,
                   "relbound_orig": bound_on_original(fom.K, red.u, fixed.u, b.abs_bound), "u_norm": u_norm,
                   **output_errors(red, fom, dofs, c)}
            for f in FIELDS:
                out[f"{r}|{f}"][i] = row[f]
        if (i + 1) % 100 == 0:
            log.info("seed %d: %d/%d queries", seed, i + 1, len(mus))
    for r in models:                                   # the rebuilt models must be the audited ones
        if not np.allclose(eta[r], audit.arrays[f"pool|nmf|{r}|eta"], rtol=ETA_CHECK_TOL, atol=1e-12):
            raise RuntimeError(f"seed {seed}, nmf {r}: recomputed eta differs from the audit")
        if not np.allclose(out[f"{r}|err_raw"], audit.arrays[f"pool|nmf|{r}|err"], rtol=1e-8, atol=1e-12):
            raise RuntimeError(f"seed {seed}, nmf {r}: recomputed error differs from the audit")
    return out


def model_summary(per_replicate: list, r: int) -> dict:
    """Pooled over replicates: acceptance of the deterministic screen on the repaired answer and quality of the repair."""
    g = lambda f: np.concatenate([d[f"{r}|{f}"] for d in per_replicate])
    conv = g("converged") > 0.5
    err_raw, err_rep, rel = g("err_raw")[conv], g("err_repaired")[conv], g("relbound")[conv]
    accepted = np.isfinite(rel) & (rel <= EPS)
    positive = err_rep > 0
    med = lambda v: float(np.median(v)) if len(v) else None
    per_rep_accept = [float(np.mean((np.isfinite(d[f"{r}|relbound"]) & (d[f"{r}|relbound"] <= EPS))[d[f"{r}|converged"] > 0.5]))
                      for d in per_replicate]
    rel_orig = g("relbound_orig")[conv]
    return {"n_queries": int(conv.sum()),
            "accepted_orig": float(np.mean(np.isfinite(rel_orig) & (rel_orig <= EPS))),
            "violations_orig": int((err_raw > rel_orig * (1 + 1e-9)).sum()),
            "relbound_orig_median": med(rel_orig[np.isfinite(rel_orig)]),
            "u_norm_min": float(g("u_norm").min()),
            "accepted": float(accepted.mean()), "accepted_max_replicate": float(max(per_rep_accept)),
            "accepted_with_contact": float((accepted & (g("contact_free")[conv] < 0.5)).mean()),
            "violations": int((err_rep > rel * (1 + 1e-9)).sum()),
            "relbound_median": med(rel[np.isfinite(rel)]),
            "effectivity_median": med(rel[positive & np.isfinite(rel)] / err_rep[positive & np.isfinite(rel)]),
            "good_raw": float((err_raw <= EPS).mean()), "good_repaired": float((err_rep <= EPS).mean()),
            "err_ratio_median": med(err_rep[err_raw > 0] / err_raw[err_raw > 0]),
            "repair_share_median": med(g("repair_share")[conv])}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problem", choices=sorted(PROBLEMS), required=True)
    parser.add_argument("--seeds", default=None, help="replicates, e.g. 0-7 (default: every audit of the problem)")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing per-replicate files")
    args = parser.parse_args()
    problem = make_problem(args.problem)
    seeds = parse_seeds(args.seeds) if args.seeds else sorted(
        int(p.stem.split("seed")[1]) for p in (RESULTS / "audits").glob(f"{args.problem}_seed*.npz"))
    if not seeds:
        raise FileNotFoundError(f"no audits for {args.problem}")
    REPAIRED_DIR.mkdir(parents=True, exist_ok=True)
    per_replicate = []
    for seed in seeds:
        path = REPAIRED_DIR / f"{args.problem}_seed{seed}.npz"
        if path.exists() and not args.overwrite:
            log.info("%s exists, reusing", path.name)
        else:
            start = time.perf_counter()
            np.savez_compressed(path, **replicate_arrays(problem, args.problem, seed))
            log.info("%s done in %.0f s", path.name, time.perf_counter() - start)
        with np.load(path) as data:
            per_replicate.append({k: data[k] for k in data.files})
    models = sorted({int(k.split("|")[0]) for k in per_replicate[0]})
    floor = StiffnessFloor(problem)
    out = {"problem": args.problem, "n_replicates": len(seeds), "eps": EPS, "seeds": SEEDS,
           "lambda_min": {"estimate": floor.estimate, "floor": floor.base, "margin": FLOOR_MARGIN,
                          "method": "shift-invert Lanczos estimate; floor verified by the inertia of K - floor I"},
           "environment": environment_info(), "models": {f"nmf|{r}": model_summary(per_replicate, r) for r in models}}
    path = RESULTS / f"repaired_{args.problem}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log.info("wrote %s", path)
    for name, v in out["models"].items():
        print(f"{args.problem} {name}: accepted {v['accepted']:.3f} (with contact {v['accepted_with_contact']:.3f}), "
              f"violations {v['violations']}, rel. bound median {v['relbound_median']:.3g}, effectivity {v['effectivity_median']}, "
              f"good raw/repaired {v['good_raw']:.3f}/{v['good_repaired']:.3f}, error ratio {v['err_ratio_median']}")


if __name__ == "__main__":
    main()
