"""The single command. Rebuilds every table and figure, of version 1 and version 2.

    python run_all.py                     tables and figures from the stored outputs (seconds)
    python run_all.py --from-scratch      version 1 from nothing: download, embedding, training, the
                                          one evaluation, the biology checks (about 2 hours, 8 threads)
    python run_all.py --from-scratch v2   version 2 from nothing (most of a night on 16 threads)
    python run_all.py --from-scratch all  both

By default nothing is fitted or embedded: the metrics, predictions and checks in results/ and
results/v2/ are taken as given, and the tables and figures are rebuilt from them. That needs
nothing but the repository.

--from-scratch runs the chain in order. Embedding and attention-pooling training run in 20-minute
parts that resume where the previous part stopped. The stored training records, heads and test
predictions are deleted first so that they are regenerated rather than reused; they remain in the git
history. Each evaluation is rehearsed on the validation set before the test sets are scored. Version
2 uses the model recorded in results/v2/model_choice.json, which the timing rule of its plan chose.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
V1_MODEL = "esm2_t12_35M_UR50D"
SEEDS = ["--seeds", "1338", "1339"]

LIGHT = [
    ("tables from the stored metrics", ["scripts/10_tables.py"]),
    ("figures from the stored outputs", ["scripts/13_figures.py"]),
    ("version 2: tables, checks and figures", ["scripts/v2/08_tables_figures.py"]),
]

HEAVY_V1 = [
    ("download the data and check it against the manifest", ["scripts/01_download_data.py"]),
    ("fetch the ESM-2 checkpoints at pinned revisions", ["scripts/02_fetch_models.py"]),
    ("count what the files contain", ["scripts/03_inspect_data.py"]),
    ("unit tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]),
    ("build the protein table", ["scripts/04_build_dataset.py"]),
    ("embed with ESM-2 35M (20-minute parts)", ["scripts/05_embed.py", "--max-minutes", "20"],
     "complete after"),
    ("check every embedding shard", ["scripts/06_check_embeddings.py"]),
    ("classical baseline", ["scripts/07_baseline.py"]),
    ("train pooling (a)", ["scripts/08_train.py", "--pooling", "a", "--select"] + SEEDS),
    ("train pooling (b)", ["scripts/08_train.py", "--pooling", "b", "--select"] + SEEDS),
    ("train pooling (c) (20-minute parts)",
     ["scripts/08_train.py", "--pooling", "c", "--select"] + SEEDS +
     ["--threads", "8", "--max-minutes", "20"], "!stopped at the time budget"),
    ("rehearse the evaluation on validation", ["scripts/09_evaluate.py", "--dry-run"]),
    ("the single evaluation of every test set", ["scripts/09_evaluate.py"]),
    ("fetch current UniProt annotation", ["scripts/11_fetch_uniprot.py"]),
    ("biology checks", ["scripts/12_biology.py"]),
]


def heavy_v2():
    choice = os.path.join(ROOT, "results", "v2", "model_choice.json")
    model = json.load(open(choice, encoding="utf-8"))["chosen"]
    return [
        ("version 2: downloads, checked against the manifest",
         ["scripts/v2/01_download.py", "--models", model]),
        ("version 2: HPA table", ["scripts/v2/02_build_hpa.py"]),
        ("version 2: remove HPA homologs of the training data (MMseqs2)",
         ["scripts/v2/03_homology.py"]),
        ("version 2: embed HPA with ESM-2 35M for the version 1 heads",
         ["scripts/v2/04_embed.py", "--model", V1_MODEL, "--jobs", "hpa", "--threads", "8"],
         "complete after"),
        ("version 2: check the 35M HPA embeddings",
         ["scripts/v2/05_check_embeddings.py", "--model", V1_MODEL]),
        ("version 2: embed with %s (20-minute parts)" % model,
         ["scripts/v2/04_embed.py", "--model", model, "--threads", "16", "--max-minutes", "20"],
         "complete after"),
        ("version 2: check the embeddings", ["scripts/v2/05_check_embeddings.py", "--model", model]),
        ("version 2: train (a)", ["scripts/v2/06_train.py", "--model", model, "--variant", "a",
                                  "--select", "--threads", "8"] + SEEDS),
        ("version 2: train (d)", ["scripts/v2/06_train.py", "--model", model, "--variant", "d",
                                  "--select", "--threads", "8"] + SEEDS),
        ("version 2: train (af)", ["scripts/v2/06_train.py", "--model", model, "--variant", "af",
                                   "--select", "--threads", "8"] + SEEDS),
        ("version 2: train (c) (20-minute parts)",
         ["scripts/v2/06_train.py", "--model", model, "--variant", "c", "--select"] + SEEDS +
         ["--threads", "16", "--max-minutes", "20"], "!stopped at the time budget"),
        ("version 2: rehearse the evaluation on validation",
         ["scripts/v2/07_evaluate.py", "--model", model, "--dry-run"]),
        ("version 2: the single evaluation", ["scripts/v2/07_evaluate.py", "--model", model]),
    ]


def run(label, args, until=None):
    """Run one step; with `until`, repeat it until its output says the work is complete."""
    print("\n=== %s" % label, flush=True)
    t0 = time.time()
    for part in range(1, 80):
        proc = subprocess.run([PY, "-I"] + args, cwd=ROOT, capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr[-2000:] if proc.returncode else "")
        sys.stdout.flush()
        if proc.returncode != 0:
            raise SystemExit("FAILED (%s): exit %d" % (label, proc.returncode))
        if until is None:
            break
        done = (until[1:] not in proc.stdout) if until.startswith("!") else (until in proc.stdout)
        if done:
            break
        print("--- part %d done, continuing" % part, flush=True)
    print("--- %s: %.0f s" % (label, time.time() - t0), flush=True)


def clear_stored_outputs(version):
    if version == "v1":
        patterns = ["results/training/*.json", "results/models/head_*.pt",
                    "results/final_metrics.json"]
        folders = ["results/predictions"]
    else:
        patterns = ["results/v2/final_metrics.json"]
        folders = ["results/v2/training", "results/v2/models", "results/v2/predictions"]
    for pattern in patterns:
        for f in glob.glob(os.path.join(ROOT, pattern)):
            os.remove(f)
    for folder in folders:
        shutil.rmtree(os.path.join(ROOT, folder), ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-scratch", nargs="?", const="v1", choices=["v1", "v2", "all"],
                    help="regenerate everything of version 1 (default), version 2, or both")
    ap.add_argument("--heavy-only", action="store_true",
                    help="with --from-scratch: stop before rebuilding tables and figures")
    args = ap.parse_args()

    if args.from_scratch:
        steps = []
        for version in (["v1", "v2"] if args.from_scratch == "all" else [args.from_scratch]):
            clear_stored_outputs(version)
            steps += HEAVY_V1 if version == "v1" else heavy_v2()
        if not args.heavy_only:
            steps += LIGHT
    else:
        for need in ["results/final_metrics.json", "results/biology_checks.json",
                     "results/predictions/test.npz", "results/v2/final_metrics.json"]:
            if not os.path.exists(os.path.join(ROOT, need)):
                raise SystemExit("missing %s -- run with --from-scratch first" % need)
        steps = LIGHT
    t0 = time.time()
    for step in steps:
        run(*step)
    print("\nall done in %.1f min" % ((time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
