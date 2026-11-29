"""The single command. Rebuilds every table and figure.

    python run_all.py                 tables and figures from the stored outputs (seconds)
    python run_all.py --from-scratch  everything: download, embedding, training, the one
                                      evaluation and the biology checks (about 2 hours on 8 CPU threads)

By default nothing is fitted or embedded: the metrics, predictions and biology checks in results/
are taken as given, and the tables and figures are rebuilt from them. That needs nothing but the
repository.

--from-scratch runs the chain in order. The embedding and the attention-pooling training run in
20-minute parts that resume where the previous part stopped. The stored training records, heads
and test predictions are deleted first so that they are regenerated rather than reused; they remain
in the git history. The evaluation is rehearsed on the validation set before the test sets are
scored.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

LIGHT = [
    ("tables from the stored metrics", ["scripts/10_tables.py"]),
    ("figures from the stored outputs", ["scripts/13_figures.py"]),
]

HEAVY = [
    ("download the data and check it against the manifest", ["scripts/01_download_data.py"]),
    ("fetch the ESM-2 checkpoints at pinned revisions", ["scripts/02_fetch_models.py"]),
    ("count what the files contain", ["scripts/03_inspect_data.py"]),
    ("unit tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]),
    ("build the protein table", ["scripts/04_build_dataset.py"]),
    ("embed with ESM-2 35M (20-minute parts)", ["scripts/05_embed.py", "--max-minutes", "20"],
     "complete after"),
    ("check every embedding shard", ["scripts/06_check_embeddings.py"]),
    ("classical baseline", ["scripts/07_baseline.py"]),
    ("train pooling (a)", ["scripts/08_train.py", "--pooling", "a", "--select",
                           "--seeds", "1338", "1339"]),
    ("train pooling (b)", ["scripts/08_train.py", "--pooling", "b", "--select",
                           "--seeds", "1338", "1339"]),
    ("train pooling (c) (20-minute parts)",
     ["scripts/08_train.py", "--pooling", "c", "--select", "--seeds", "1338", "1339",
      "--threads", "8", "--max-minutes", "20"], "!stopped at the time budget"),
    ("rehearse the evaluation on validation", ["scripts/09_evaluate.py", "--dry-run"]),
    ("the single evaluation of every test set", ["scripts/09_evaluate.py"]),
    ("fetch current UniProt annotation", ["scripts/11_fetch_uniprot.py"]),
    ("biology checks", ["scripts/12_biology.py"]),
]


def run(label, args, until=None):
    """Run one step; with `until`, repeat it until its output says the work is complete."""
    print("\n=== %s" % label, flush=True)
    t0 = time.time()
    for part in range(1, 30):
        proc = subprocess.run([PY, "-I"] + args, cwd=ROOT, capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr[-2000:] if proc.returncode else "")
        if proc.returncode != 0:
            raise SystemExit("FAILED (%s): exit %d" % (label, proc.returncode))
        if until is None:
            break
        done = (until[1:] not in proc.stdout) if until.startswith("!") else (until in proc.stdout)
        if done:
            break
        print("--- part %d done, continuing" % part, flush=True)
    print("--- %s: %.0f s" % (label, time.time() - t0), flush=True)


def clear_stored_outputs():
    for pattern in ["results/training/*.json", "results/models/head_*.pt",
                    "results/final_metrics.json"]:
        for f in glob.glob(os.path.join(ROOT, pattern)):
            os.remove(f)
    shutil.rmtree(os.path.join(ROOT, "results", "predictions"), ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-scratch", action="store_true",
                    help="also download, embed, train and evaluate (about 2 hours)")
    args = ap.parse_args()

    if args.from_scratch:
        clear_stored_outputs()
        steps = HEAVY + LIGHT
    else:
        for need in ["results/final_metrics.json", "results/biology_checks.json",
                     "results/predictions/test.npz"]:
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
