"""Task 1 on the low-censoring element subset.

Question: does the leave-one-survey-out (LOSO) penalty persist when the predictors
carry (almost) no detection-limit censoring pattern?

The 18 elements below are left-censored in at most 0.5% of samples in every one of
GEMAS, NGSA and NASGL, so the censoring pattern is essentially absent from both the
predictors and the targets. Same harness, folds, model, seed, imputation (half_lld)
and covariates (environmental) as the headline Task 1 runs.

Run from the harness folder (Windows PowerShell):
    python run_low_censoring_subset.py

Resumable: each protocol writes its own CSV and is skipped on a rerun if present.
Outputs: ..\\results\\low_censoring_subset\\
"""
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geoshift import tasks                      # noqa: E402
from geoshift.data import load_observational    # noqa: E402

LOW_CENSORING_ELEMENTS = ["Al", "Ba", "Ce", "Cr", "Fe", "Ga", "La", "Nb", "Ni",
                          "Pb", "Rb", "Sc", "Sr", "Th", "Ti", "U", "V", "Y"]
PROTOCOLS = ["random_k3", "environmental_k3", "spatial_k3", "loso"]
OUT = os.path.join(HERE, "..", "results", "low_censoring_subset")


def result_file(protocol):
    return os.path.join(OUT, f"task1_{protocol}_half_lld_environmental_low18.csv")


def main():
    os.makedirs(OUT, exist_ok=True)
    meta, conc, mask, lod = load_observational(LOW_CENSORING_ELEMENTS)
    residual = 100 * mask[LOW_CENSORING_ELEMENTS].to_numpy(float).mean()
    print(f"residual left-censoring in the subset: {residual:.3f}% of cells")

    for p in PROTOCOLS:
        f = result_file(p)
        if os.path.exists(f):
            print(f"{p}: already done, skipped")
            continue
        t0 = time.time()
        rows = tasks.task1(p, elements=LOW_CENSORING_ELEMENTS,
                           imputation="half_lld", covariates="environmental")
        pd.DataFrame(rows).to_csv(f + ".part", index=False)
        os.replace(f + ".part", f)
        print(f"{p}: done in {(time.time() - t0) / 60:.1f} min")

    per_element = {}
    for p in PROTOCOLS:
        d = pd.read_csv(result_file(p))
        d = d[d.status == "ok"]
        per_element[p] = d.groupby("element").rmse_log10.mean()
    df = pd.DataFrame(per_element)
    mean = df.mean()
    gap = mean["loso"] - mean["random_k3"]
    lines = [f"residual censoring: {residual:.3f}% of cells",
             "mean RMSE (log10): " + ", ".join(f"{p} {mean[p]:.4f}" for p in PROTOCOLS),
             f"LOSO / random ratio: {mean['loso'] / mean['random_k3']:.3f}",
             f"LOSO minus random: {gap:+.4f}",
             f"elements worse under LOSO: {int((df.loso > df.random_k3).sum())} of {len(df)}"]
    for p in ("environmental_k3", "spatial_k3"):
        lines.append(f"share of LOSO gap, {p}: {(mean[p] - mean['random_k3']) / gap:.3f}")
    df.to_csv(os.path.join(OUT, "summary_low18_per_element.csv"))
    with open(os.path.join(OUT, "summary_low18.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
