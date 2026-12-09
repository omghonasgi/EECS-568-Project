"""Interpretability for CodeRETAIN (extra credit): which codes drive the predicted risk.

For each test admission, RETAIN's contribution of code i (feature type k) to the logit is
    omega_i = alpha_i * w_k^T (beta_i * v_i)
and the omegas of all codes plus the fc bias add up exactly to the logit.

    python interpret_retain.py --task mortality --seed 42
Writes to output/interpret_<run>/:
    top_codes.csv     mean contribution per code over test positives (codes seen >= --min_count times)
    case_studies.csv  per-code contributions for the --cases most confident true positives
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import torch
from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.utils import set_seed

from retain_model import CodeRETAIN
from train import SPLIT_SEED, TASKS

FEATURES = ["conditions", "procedures", "drugs"]
PREFIX = {"conditions": "DX", "procedures": "PX", "drugs": "RX"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, default="mortality")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="./output")
    ap.add_argument("--min_count", type=int, default=10)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--cases", type=int, default=3)
    args = ap.parse_args()

    run = f"{args.task}_code_retain_seed{args.seed}"
    with open(os.path.join(args.output, f"result_{run}.json")) as f:
        cfg = json.load(f)["config"]

    # same data, cohort and split as train.py
    base = MIMIC3Dataset(root=cfg["root"], tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
                         dev=cfg["dev"], refresh_cache=False)
    sample_dataset = base.set_task(TASKS[args.task])
    _, _, test_ds = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
    test_dl = get_dataloader(test_ds, batch_size=256, shuffle=False)

    set_seed(args.seed)
    kwargs = {k: cfg[k] for k in ("embedding_dim", "dropout") if cfg.get(k) is not None}
    model = CodeRETAIN(sample_dataset, FEATURES, "label", "binary", **kwargs)
    model.load_state_dict(torch.load(os.path.join(args.output, run, "best.ckpt"), map_location=model.device))
    model.eval()

    sums, counts = defaultdict(float), defaultdict(int)
    positives = []  # (prob, visit_id, [(type, code, omega), ...])
    for batch in test_dl:
        con = model.contributions(**batch)
        for b, (p, y) in enumerate(zip(con["y_prob"], con["y_true"])):
            if y != 1:
                continue
            per_code = [(k, code, w) for k in FEATURES for code, w in con[k][b]]
            for k, code, w in per_code:
                sums[(k, code)] += w
                counts[(k, code)] += 1
            positives.append((p, batch["visit_id"][b], per_code))

    out_dir = os.path.join(args.output, f"interpret_{run}")
    os.makedirs(out_dir, exist_ok=True)
    rows = [(k, c, sums[(k, c)] / n, n) for (k, c), n in counts.items() if n >= args.min_count]
    with open(os.path.join(out_dir, "top_codes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "code", "mean_contribution", "count_in_test_positives"])
        for k in FEATURES:
            for r in sorted((r for r in rows if r[0] == k), key=lambda r: -r[2])[: args.top]:
                w.writerow([PREFIX[k], r[1], f"{r[2]:.4f}", r[3]])

    positives.sort(key=lambda t: -t[0])
    with open(os.path.join(out_dir, "case_studies.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["visit_id", "pred_prob", "type", "code", "contribution"])
        for p, vid, per_code in positives[: args.cases]:
            for k, code, c in sorted(per_code, key=lambda t: -t[2]):
                w.writerow([vid, f"{p:.4f}", PREFIX[k], code, f"{c:.4f}"])

    print(f"test positives: {len(positives)}; wrote {out_dir}/top_codes.csv and case_studies.csv")
    for k in FEATURES:
        best = sorted((r for r in rows if r[0] == k), key=lambda r: -r[2])[:5]
        print(PREFIX[k], ", ".join(f"{r[1]} ({r[2]:+.2f})" for r in best))


if __name__ == "__main__":
    main()
