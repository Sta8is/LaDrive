"""HD-Score of a HUGSIM official436 run, with the aggregation of the paper.

    python hugsim/aggregate.py --root $HUGSIM_OUT --agent ladrive [--out results.json]

An episode is a folder <root>/**/<dataset>_<agent>/<scene>_<difficulty>[_NN]/ that holds eval.json (written by the
simulator at the end of the episode). The dataset is the one of nuscenes / kitti360 / waymo / pandaset named in the
parent folder, the difficulty (easy / medium / hard / extreme) the one named in the episode folder.
An episode counts as scored only if the agent finished it: no ladrive_crash.json next to eval.json, and
ladrive_plans.json present (the agent writes it when the simulator says Done). Anything else is listed as missing.

Per episode, HD-Score = PDMS x route completion (RC); eval.json has nc, dac, ttc, c, pdms, rc, hdscore.
Aggregation (the HUGSIM benchmark and WA-JEPA's appendix): inside each difficulty level, average the scenarios of
each dataset, then average the four datasets; the overall number weights the levels by their scenario counts in
official436 (easy 80, medium 157, hard 96, extreme 103). Two alternatives are printed as well: the mean over the
four datasets of the dataset means, and the mean over all scored scenarios. Missing episodes are left out of the
means (never counted as zero), so complete the run before comparing.
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np

DATASETS = ["nuscenes", "kitti360", "waymo", "pandaset"]
TIERS = ["easy", "medium", "hard", "extreme"]
TIER_COUNTS = {"easy": 80, "medium": 157, "hard": 96, "extreme": 103}
DATASET_COUNTS = {"nuscenes": 88, "pandaset": 127, "kitti360": 113, "waymo": 108}
KEYS = ["nc", "dac", "ttc", "c", "pdms", "rc", "hdscore"]
NAMES = {"nc": "NC", "dac": "DAC", "ttc": "TTC", "c": "Comf.", "pdms": "PDMS", "rc": "RC", "hdscore": "HD-Score"}


def mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


def collect(root, agent):
    recs, problems = [], []
    for ev in sorted(glob.glob(os.path.join(root, "**", "eval.json"), recursive=True)):
        d = os.path.dirname(ev)
        parent = os.path.basename(os.path.dirname(d))
        if not parent.endswith("_" + agent):
            continue
        ds = next((x for x in DATASETS if x in parent), None)
        tier = next((t for t in TIERS if re.search(rf"(^|[_-]){t}([_-]|$)", os.path.basename(d))), None)
        if ds is None or tier is None:
            problems.append((d, "cannot read dataset / difficulty from the folder names"))
            continue
        crashed = os.path.exists(os.path.join(d, "ladrive_crash.json")) or os.path.exists(os.path.join(d, "latent_wam_crash.json"))
        finished = any(os.path.exists(os.path.join(d, n)) for n in ("ladrive_plans.json", "latent_wam_plans.json"))
        if crashed or not finished:
            problems.append((d, "agent crashed" if crashed else "agent did not finish"))
            continue
        e = json.load(open(ev))
        recs.append(dict(dataset=ds, tier=tier, dir=d, **{k: float(e[k]) for k in KEYS}))
    return recs, problems


def aggregate(recs):
    def tier_mean(k, tier):
        per = [mean([r[k] for r in recs if r["dataset"] == d and r["tier"] == tier]) for d in DATASETS]
        return mean([p for p in per if p == p])

    def paper_rule(k):
        vals = {t: tier_mean(k, t) for t in TIERS}
        used = [t for t in TIERS if vals[t] == vals[t]]
        return sum(TIER_COUNTS[t] * vals[t] for t in used) / sum(TIER_COUNTS[t] for t in used)

    return dict(
        main={k: paper_rule(k) for k in KEYS},
        by_tier={t: tier_mean("hdscore", t) for t in TIERS},
        dataset_uniform={k: mean([mean([r[k] for r in recs if r["dataset"] == d]) for d in DATASETS
                                  if any(r["dataset"] == d for r in recs)]) for k in KEYS},
        scenario_uniform={k: mean([r[k] for r in recs]) for k in KEYS},
        per_dataset={d: mean([r["hdscore"] for r in recs if r["dataset"] == d]) for d in DATASETS},
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with the episode folders (HUGSIM_OUT, or a subfolder)")
    ap.add_argument("--agent", default="ladrive", help="agent name given to HUGSIM (--ad)")
    ap.add_argument("--out", help="write the numbers as json")
    a = ap.parse_args()
    recs, problems = collect(a.root, a.agent)
    n_ds = collections.Counter(r["dataset"] for r in recs)
    print(f"{len(recs)} of 436 scenarios scored: " + ", ".join(f"{d} {n_ds[d]}/{DATASET_COUNTS[d]}" for d in DATASETS))
    for d, why in problems:
        print(f"  not scored: {d} ({why})")
    if not recs:
        return
    res = aggregate(recs)
    if len(recs) != 436:
        print("WARNING: incomplete run; missing episodes are left out of the means, so the numbers are not comparable.")
    print("\n" + " | ".join(f"{NAMES[k]:>8}" for k in KEYS))
    print(" | ".join(f"{res['main'][k]:8.4f}" for k in KEYS) + "   (paper rule)")
    print(" | ".join(f"{res['dataset_uniform'][k]:8.4f}" for k in KEYS) + "   (mean of the dataset means)")
    print(" | ".join(f"{res['scenario_uniform'][k]:8.4f}" for k in KEYS) + "   (mean over scenarios)")
    print("\nHD-Score by difficulty: " + ", ".join(f"{t} {res['by_tier'][t]:.4f}" for t in TIERS))
    print("HD-Score by dataset (over its scenarios): " + ", ".join(f"{d} {res['per_dataset'][d]:.4f}" for d in DATASETS))
    if a.out:
        json.dump(dict(n_scored=len(recs), not_scored=[list(p) for p in problems], **res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
