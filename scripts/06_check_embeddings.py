"""Check every embedding shard against the protein table and collect the pooled vectors.

    python scripts/06_check_embeddings.py [--log logs/embed_35M.log]

For every job: the accessions are those of the table in the same order, each protein has as
many residue vectors as its model-visible sequence has residues, nothing is NaN or infinite,
and the stored pooled means agree with the stored residues. Then the pooled vectors are written
to one file per job (pooled_<job>.npz) and results/embedding_report.json records time, memory,
disk and the read speed of the residue files (which bounds the attention-pooling training).
"""

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402

JOBS = ["train", "val", "test", "hard", "cn", "test:N30", "test:M30", "test:C30"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2_t12_35M_UR50D")
    ap.add_argument("--log", default=os.path.join(common.ROOT, "logs", "embed_35M.log"))
    args = ap.parse_args()
    base = os.path.join(common.ROOT, "data", "embeddings", args.model)
    df = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    summary = json.load(open(os.path.join(base, "summary.json"), encoding="utf-8"))
    rng = np.random.default_rng(0)

    report = {"model": args.model, "jobs": {}}
    read_bytes, read_s = 0, 0.0
    for job in JOBS:
        s, _, variant = job.partition(":")
        sub = df[df["set"] == s]
        want_accs = list(sub["acc"])
        want_len = [len(common.model_variant(q, variant or "full")) for q in sub["seq"]]
        d = os.path.join(base, job.replace(":", "_"))
        n_shards = summary["jobs"][job]["shards"]
        accs, lens, mean_all, mean_first = [], [], [], []
        worst_pool_diff, finite = 0.0, True
        for i in range(n_shards):
            meta = np.load(os.path.join(d, "shard_%05d_meta.npz" % i))
            t0 = time.time()
            res = np.load(os.path.join(d, "shard_%05d.npy" % i))
            read_s += time.time() - t0
            read_bytes += res.nbytes
            off = meta["offsets"]
            if res.dtype != np.float16 or res.shape != (off[-1], 480):
                raise SystemExit("%s shard %d: shape %s dtype %s" % (job, i, res.shape, res.dtype))
            finite &= bool(np.isfinite(res).all())
            finite &= bool(np.isfinite(meta["mean_all"]).all() and
                           np.isfinite(meta["mean_first30"]).all())
            for k in rng.choice(len(off) - 1, size=min(3, len(off) - 1), replace=False):
                h = res[off[k]:off[k + 1]].astype(np.float32)
                worst_pool_diff = max(worst_pool_diff,
                                      float(np.abs(h.mean(0) - meta["mean_all"][k]).max()))
            accs += list(meta["accs"])
            lens += list(np.diff(off))
            mean_all.append(meta["mean_all"])
            mean_first.append(meta["mean_first30"])
            del res
        if accs != want_accs:
            raise SystemExit("%s: accessions differ from the table" % job)
        if [int(x) for x in lens] != want_len:
            raise SystemExit("%s: residue counts differ from the model-visible lengths" % job)
        if not finite:
            raise SystemExit("%s: non-finite values" % job)
        np.savez(os.path.join(base, "pooled_%s.npz" % job.replace(":", "_")),
                 accs=np.array(accs), mean_all=np.concatenate(mean_all),
                 mean_first30=np.concatenate(mean_first))
        report["jobs"][job] = {"proteins": len(accs), "residues": int(sum(lens)),
                               "max_abs_diff_stored_vs_recomputed_mean": worst_pool_diff}
        print("%-9s ok  %5d proteins  %8d residues  pooled-check %.1e"
              % (job, len(accs), sum(lens), worst_pool_diff), flush=True)

    mom = np.load(os.path.join(base, "train_residue_moments.npz"))
    if not (mom["sd"] > 0).all():
        raise SystemExit("a dimension has zero sd over the training residues")

    # Wall time and peak memory are read from the embedding log when there is one; a run through
    # run_all.py keeps no such log, and these fields are then left empty.
    peaks, inv = [], []
    if os.path.exists(args.log):
        with open(args.log, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = re.search(r"peak\s+(\d+) MB", line)
                if m:
                    peaks.append(int(m.group(1)))
                m = re.search(r"after ([\d.]+) min", line)
                if m:
                    inv.append(float(m.group(1)))
    report.update({
        "threads": 8,
        "compute_minutes_in_shards": summary["compute_minutes"],
        "wall_minutes": round(sum(inv), 1) if inv else None,
        "invocations": len(inv) if inv else None,
        "residues": summary["residues"],
        "residues_per_second": round(summary["residues"] / (summary["compute_minutes"] * 60)),
        "peak_working_set_mb": max(peaks) if peaks else None,
        "disk_gb": summary["disk_gb"],
        "train_residues_in_moments": int(mom["count"]),
        "train_residue_sd_min_max": [float(mom["sd"].min()), float(mom["sd"].max())],
        "residue_file_read_gb_per_s": round(read_bytes / 1e9 / read_s, 2),
    })
    with open(os.path.join(common.ROOT, "results", "embedding_report.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "jobs"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
