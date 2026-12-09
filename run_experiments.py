"""One command for every run in the report, then the two required tables.

    python run_experiments.py                 # all runs (skips runs whose result JSON exists)
    python run_experiments.py --tables_only   # only rebuild the tables from output/result_*.json
    python run_experiments.py --force         # rerun everything

Runs: {rnn, retain, code_retain} x {mortality, los} x seeds {42, 43, 44}
      + mortality ablations of code_retain: no_alpha, no_beta, no_alpha+no_beta (3 seeds each)
Tables: output/table1_baseline_comparison.md, output/table2_ablation_mortality.md (mean +- std over seeds)
"""
import argparse
import glob
import json
import os
import statistics
import subprocess
import sys

SEEDS = [42, 43, 44]
TASKS = ["mortality", "los"]
MAIN_MODELS = ["rnn", "retain", "code_retain"]
ABLATIONS = [["--no_alpha"], ["--no_beta"], ["--no_alpha", "--no_beta"]]
LABELS = {"rnn": "Baseline (RNN)", "retain": "Stock PyHealth RETAIN (visit-level, alpha = 1)",
          "code_retain": "CodeRETAIN (ours)"}
ABL_LABELS = {"full": "CodeRETAIN (full)", "noalpha": "w/o alpha (uniform code attention)",
              "nobeta": "w/o beta (gate = 1)", "noalpha_nobeta": "w/o alpha and beta (mean of embeddings)"}


def run_name(task, model, flags, seed):
    variant = ("_noalpha" if "--no_alpha" in flags else "") + ("_nobeta" if "--no_beta" in flags else "")
    return f"{task}_{model}{variant}_seed{seed}"


def run_all(args):
    jobs = [(t, m, [], s) for m in MAIN_MODELS for t in TASKS for s in SEEDS]
    jobs += [("mortality", "code_retain", f, s) for f in ABLATIONS for s in SEEDS]
    for i, (task, model, flags, seed) in enumerate(jobs, 1):
        name = run_name(task, model, flags, seed)
        if not args.force and os.path.exists(os.path.join(args.output, f"result_{name}.json")):
            print(f"[{i}/{len(jobs)}] skip {name} (done)")
            continue
        cmd = [sys.executable, "train.py", "--config", f"configs/{model}.json", "--task", task,
               "--seed", str(seed), "--output", args.output, *flags]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        print(f"[{i}/{len(jobs)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


def load_results(output):
    rows = []
    for path in glob.glob(os.path.join(output, "result_*.json")):
        with open(path) as f:
            rows.append(json.load(f))
    return rows


def stats(rows, key):
    vals = [r[key] for r in rows]
    if not vals:
        return None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0), len(vals)


def fmt(s):
    return "n/a" if s is None else f"{s[0]:.4f} ± {s[1]:.4f}" + ("" if s[2] == 3 else f" (n={s[2]})")


def pick(rows, task, model, variant="full"):
    return [r for r in rows if r["task"] == task and r["model"] == model and r.get("variant", "full") == variant]


def tables(output):
    rows = load_results(output)
    cols = [("mortality", "test_auprc", "Mortality AUPRC"), ("mortality", "test_auroc", "Mortality AUROC"),
            ("los", "test_auprc", "Prolonged stay AUPRC"), ("los", "test_auroc", "Prolonged stay AUROC")]
    lines = ["| Model | " + " | ".join(c[2] for c in cols) + " | Params | s/epoch |",
             "|---" * (len(cols) + 3) + "|"]
    for model in MAIN_MODELS:
        cells = [fmt(stats(pick(rows, t, model), k)) for t, k, _ in cols]
        r = pick(rows, "mortality", model)
        params = f"{r[0]['params']:,}" if r else "n/a"
        spe = f"{statistics.mean(x['seconds_per_epoch'] for x in r):.1f}" if r else "n/a"
        lines.append(f"| {LABELS[model]} | " + " | ".join(cells) + f" | {params} | {spe} |")
    for model in ["retain", "code_retain"]:
        cells = []
        for t, k, _ in cols:
            a, b = stats(pick(rows, t, model), k), stats(pick(rows, t, "rnn"), k)
            cells.append("n/a" if a is None or b is None else f"{a[0] - b[0]:+.4f}")
        lines.append(f"| Δ ({LABELS[model].split(' (')[0]} − Baseline) | " + " | ".join(cells) + " | | |")
    t1 = "\n".join(lines)

    lines = ["| Model variant | AUPRC | AUROC | Params |", "|---|---|---|---|"]
    for variant, label in ABL_LABELS.items():
        r = pick(rows, "mortality", "code_retain", variant)
        params = f"{r[0]['params']:,}" if r else "n/a"
        lines.append(f"| {label} | {fmt(stats(r, 'test_auprc'))} | {fmt(stats(r, 'test_auroc'))} | {params} |")
    t2 = "\n".join(lines)

    note = "Every cell: mean ± std over seeds 42, 43, 44 on the test split (official cohort, split seed 42).\n"
    with open(os.path.join(output, "table1_baseline_comparison.md"), "w", encoding="utf-8") as f:
        f.write("# Table 1: Baseline comparison, both tasks\n\n" + note + "\n" + t1 + "\n")
    with open(os.path.join(output, "table2_ablation_mortality.md"), "w", encoding="utf-8") as f:
        f.write("# Table 2: Ablation study on mortality\n\n" + note + "\n" + t2 + "\n")
    print(t1, "\n\n" + t2)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252 (no ± / Δ)
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="./output")
    ap.add_argument("--epochs", type=int, default=None, help="override the configs (e.g. 1 for a quick check)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tables_only", action="store_true")
    args = ap.parse_args()
    if not args.tables_only:
        run_all(args)
    tables(args.output)
