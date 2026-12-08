"""Write the manuscript tables to ``paper/tables/*.tex`` from generated keys (manuscript_plan.md Sections 4 and 6).

Every cell is a ``\\R{key}`` reference, so the tables use the same rounding as the text. Each key is checked against
``paper/numbers.tex`` (run ``make_numbers.py`` first); a missing key stops the script.

Usage, from the project folder:
    .venv\\Scripts\\python paper_tools\\make_tables.py
Outputs: ``tables/rates.tex`` (Section 7), ``tables/equal_budget.tex`` (Section 6), ``tables/layered_speedup.tex`` (Section 9).
"""

import logging
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
TABLES = PAPER / "tables"
PROBLEMS = (("membrane", "Membrane"), ("block", "Block"), ("layered", "Layered block"))
CROSSFIT_T = {"membrane": 400, "block": 240, "layered": 160}          # the larger budget of run_crossfit.py
CROSSFIT_MODELS = {"membrane": (24, 36, 48), "block": (8, 12, 16, 24), "layered": (8, 12, 16, 24)}

log = logging.getLogger("make_tables")


def known_keys() -> set:
    text = (PAPER / "numbers.tex").read_text(encoding="utf-8")
    return set(re.findall(r"\\csname res@(.*?)\\endcsname", text))


class Cells:
    """``R(key)`` returns ``\\R{key}`` after checking the key exists."""

    def __init__(self):
        self.keys = known_keys()

    def __call__(self, key: str) -> str:
        if key not in self.keys:
            raise KeyError(f"no generated number {key!r}; run make_numbers.py or fix the key")
        return f"\\R{{{key}}}"


def rates_table(R: Cells) -> str:
    """Failure rate, AUC of eta and calibration budgets: expected (n_min / p) and for a 95 % chance of n_min failures."""
    rows = []
    for name, label in PROBLEMS:
        keys = {k.split(".")[3] + "|" + k.split(".")[4] for k in R.keys
                if k.startswith(f"coverage.{name}.rates.") and k.endswith(".p")}
        order = sorted(keys, key=lambda s: (s.split("|")[0] != "svd", int(s.split("|")[1])))   # SVD control first
        for i, mk in enumerate(order):
            kind, r = mk.split("|")
            pre = f"coverage.{name}.rates.{kind}.{r}"
            auc = R(f"{pre}.auc") if f"{pre}.auc" in R.keys else "--"
            need = lambda field, a: R(f"{pre}.{field}@{a}") if f"{pre}.{field}@{a}" in R.keys else "--"
            first = label if i == 0 else ""
            rows.append(f"{first} & {kind.upper()} {r} & {R(pre + '.p')} & [{R(pre + '.p_ci.0')}, {R(pre + '.p_ci.1')}] & "
                        f"{auc} & {need('queries_needed', '0.05')} & {need('queries_needed95', '0.05')} & "
                        f"{need('queries_needed', '0.1')} & {need('queries_needed95', '0.1')} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    head = [r"\begin{tabular}{llrcrrrrr}", r"\toprule",
            r" & & & & & \multicolumn{2}{c}{queries, $\alpha = 0.05$} & \multicolumn{2}{c}{queries, $\alpha = 0.1$} \\",
            r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
            r"Benchmark & Dual basis & $p$ & 95\,\% interval & AUC of $\eta$ & $n_{\min}/p$ & 95\,\% & $n_{\min}/p$ & 95\,\% \\",
            r"\midrule"]
    return "\n".join(head + rows + [r"\end{tabular}"]) + "\n"


def equal_budget_table(R: Cells, alpha: str) -> str:
    rows = []
    for name, label in PROBLEMS:
        T = CROSSFIT_T[name]
        for i, r in enumerate(CROSSFIT_MODELS[name]):
            cells = []
            for variant in ("eta", "split", "xconf"):
                pre = f"crossfit.{name}.nmf.{r}.{T}.{variant}.cc{alpha}"
                cells.append(f"{R(pre + '.miss')} & {R(pre + '.fpr')} & {R(pre + '.defined')}")
            first = f"{label}, $T = {T}$" if i == 0 else ""
            rows.append(f"{first} & NMF {r} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    head = ("\\begin{tabular}{ll" + "rrr" * 3 + "}\n\\toprule\n"
            " & & \\multicolumn{3}{c}{$\\eta$} & \\multicolumn{3}{c}{learned, split} & \\multicolumn{3}{c}{learned, cross-fitted} \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n"
            "Benchmark & Model & miss & false al. & def. & miss & false al. & def. & miss & false al. & def. \\\\\n\\midrule\n")
    return head + "\n".join(rows) + "\n\\end{tabular}\n"


LAYERED_PIPELINES = (   # (label, guarantee, result-cell prefix; None for the exact-error screen)
    (r"all to full-order solve, warm start", "--", "eta@160.flag_all"),
    (r"$\eta$, $\cc(0.1)$", "proved", "eta@160.cc0.1"),
    (r"learned, split 40\,/\,120, $\cc(0.1)$", "proved", "learned@160:40.cc0.1"),
    (r"learned, split 80\,/\,80, $\cc(0.1)$", "proved", "learned@160:80.cc0.1"),
    (r"learned, cross-fitted, $\xconf(0.1)$", "measured", "xconf@160.cc0.1"),
    (r"exact-error screen (reference)", "--", None),
)


def layered_speedup_table(R: Cells) -> str:
    """Layered block at T = 160: every pipeline per model, with the guarantee it carries (Section 4.5.3)."""
    rows = []
    opt = lambda key: R(key) if key in R.keys else "--"
    for r in (8, 12, 16, 24):
        pre = f"learned.speedup.layered.models.nmf.{r}"
        for i, (label, guarantee, cell) in enumerate(LAYERED_PIPELINES):
            first = f"NMF {r} & {R(pre + '.silent_rate')}" if i == 0 else " & "
            if cell is None:
                c = f"{pre}.exact_error"
                vals = [f"{R(c + '.speedup_cold')} / {R(c + '.speedup_warm')}", "0", "--", R(c + ".fallback"), "--"]
            elif cell.endswith("flag_all"):          # no screen: nothing is accepted, nothing is missed
                c = f"{pre}.{cell}"
                vals = [f"{R(c + '.speedup_cold')} / {R(c + '.speedup_warm')}", "0", "--", R(c + ".fallback"), "--"]
            else:
                c = f"{pre}.{cell}"
                vals = [f"{R(c + '.speedup_cold')} / {R(c + '.speedup_warm')}", R(c + ".miss_rate"),
                        opt(c + ".miss_rate_if_defined"), R(c + ".fallback"), R(c + ".defined")]
            rows.append(f"{first} & {label} & {guarantee} & " + " & ".join(vals) + r" \\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    head = [r"\begin{tabular}{lrllrrrrr}", r"\toprule",
            r" & & & & & \multicolumn{2}{c}{miss rate} & & \\", r"\cmidrule(lr){6-7}",
            r"Model & $p$ & Pipeline & Guarantee & speedup, cold / warm & all draws & if defined & fallback & defined \\",
            r"\midrule"]
    return "\n".join(head + rows + [r"\end{tabular}"]) + "\n"


def layered_cost_table(R: Cells) -> str:
    """One-time and per-query costs of the screened pipeline on the layered block, with the cross-fitted rule at alpha 0.1."""
    sizes = (8, 12, 16, 24)
    end = r" \\"
    row = lambda label, key: label + " & " + " & ".join(R(f"sum.J.cost.{n}.{key}") for n in sizes) + end
    same = lambda label, key: label + " & " + " & ".join([r"\R{" + key + "}"] * 4) + end
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", "Model & " + " & ".join(f"NMF {n}" for n in sizes) + end, r"\midrule",
             r"\multicolumn{5}{l}{\emph{One time (s)}}" + end,
             same("Training snapshots and model construction", "sum.J.build.seconds"),
             same(r"Calibration solves, $T = \R{learned.speedup.layered.budget}$", "sum.J.calib.seconds"),
             row("Fitting of the cross-fitted indicator", "fit"),
             r"\midrule", r"\multicolumn{5}{l}{\emph{Per query (ms)}}" + end,
             row(r"Reduced solve and $\eta$", "rom"), row("Features of the learned indicator", "feat"),
             row("Full-order solve, cold start", "cold"), row("Full-order solve, warm start", "warm"),
             row("Screened pipeline, cold fallback", "pipe_cold"), row("Screened pipeline, warm fallback", "pipe_warm"),
             r"\midrule", r"\multicolumn{5}{l}{\emph{Queries until the one-time cost is repaid}}" + end,
             row("Calibration and fitting, warm fallback", "q_warm"), row("As above plus model construction, warm fallback", "qall_warm"),
             r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def eps_table(R: Cells) -> str:
    """Failure rate, AUC of eta and calibration queries at alpha 0.05 for three error tolerances, every NMF model."""
    tolerances = ("0.02", "0.05", "0.1")
    rows = []
    for name, label in PROBLEMS:
        sizes = sorted({int(m.group(1)) for k in R.keys if (m := re.match(rf"eps\.{name}\.nmf\.(\d+)\.", k))})
        for i, r in enumerate(sizes):
            kind = "nmf"
            cells = []
            for tol in tolerances:
                pre = f"eps.{name}.{kind}.{r}.{tol}"
                auc = R(f"{pre}.auc") if f"{pre}.auc" in R.keys else "--"
                need = R(f"{pre}.need@0.05") if f"{pre}.need@0.05" in R.keys else "--"
                cells += [R(f"{pre}.p"), auc, need]
            rows.append((label if i == 0 else "") + f" & NMF {r} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    head = ("\\begin{tabular}{ll" + "rrr" * 3 + "}\n\\toprule\n"
            " & & \\multicolumn{3}{c}{$\\varepsilon = \\R{sum.E.eps.lo}$} & \\multicolumn{3}{c}{$\\varepsilon = \\R{sum.E.eps.mid}$} & "
            "\\multicolumn{3}{c}{$\\varepsilon = \\R{sum.E.eps.hi}$} \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n"
            "Benchmark & Model & $p$ & AUC & queries & $p$ & AUC & queries & $p$ & AUC & queries \\\\\n\\midrule\n")
    return head + "\n".join(rows) + "\n\\end{tabular}\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not (PAPER / "numbers.tex").exists():
        raise FileNotFoundError("paper/numbers.tex missing; run make_numbers.py first")
    TABLES.mkdir(exist_ok=True)
    R = Cells()
    outputs = {"rates.tex": rates_table(R), "equal_budget.tex": equal_budget_table(R, "0.1"),
               "equal_budget_005.tex": equal_budget_table(R, "0.05"), "layered_speedup.tex": layered_speedup_table(R),
               "eps.tex": eps_table(R), "layered_cost.tex": layered_cost_table(R)}
    for name, text in outputs.items():
        (TABLES / name).write_text("% Generated by paper_tools/make_tables.py. Do not edit.\n" + text, encoding="utf-8")
        log.info("wrote %s", TABLES / name)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
