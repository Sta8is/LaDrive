"""Print the scores of evaluation runs.

    python scripts/summarize_scores.py $NAVSIM_EXP_ROOT/<NAME>_navtest_v1 $NAVSIM_EXP_ROOT/<NAME>_navtest_v2 ...
    python scripts/summarize_scores.py $NAVSIM_EXP_ROOT/<NAME>_navhard

Each argument is an `experiment_name` folder; every timestamped run inside it is one evaluation. The score of a
run is the last row of its CSV (the average over scenes). For several runs (navhard is evaluated 3 times) the mean
and the sample standard deviation are printed.
"""
import glob
import os
import sys

import pandas as pd


def run_score(csv_path):
    df = pd.read_csv(csv_path)
    return 100.0 * float(df["score"].iloc[-1])


def main():
    for folder in sys.argv[1:]:
        csvs = sorted(glob.glob(os.path.join(folder, "*", "*.csv")))
        if not csvs:
            print(f"{folder}: no results")
            continue
        s = pd.Series([run_score(c) for c in csvs])
        if len(s) == 1:
            print(f"{os.path.basename(folder.rstrip('/'))}: {s.iloc[0]:.2f}")
        else:
            runs = ", ".join(f"{v:.2f}" for v in s)
            print(f"{os.path.basename(folder.rstrip('/'))}: {s.mean():.2f} ± {s.std(ddof=1):.2f} over {len(s)} runs ({runs})")


if __name__ == "__main__":
    main()
