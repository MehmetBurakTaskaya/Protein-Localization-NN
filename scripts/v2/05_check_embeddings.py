"""Check every version 2 embedding shard against its table and collect the pooled vectors.

    python scripts/v2/05_check_embeddings.py --model esm2_t33_650M_UR50D [--out DIR]

Accessions in table order, one residue vector per model-visible residue, nothing non-finite.
Writes pooled_<job>.npz (mean over all residues, first 30, last 10) next to the shards and
results/v2/embedding_report_<model>.json.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2common as V  # noqa: E402

common = V.common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    base = args.out or os.path.join(V.EMB, args.model)
    summary = json.load(open(os.path.join(base, "summary.json"), encoding="utf-8"))
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    hpa = pd.read_parquet(V.HPA_TABLE)
    report = {"model": args.model, "jobs": {}}
    read_bytes, read_s = 0, 0.0
    for job, info in summary["jobs"].items():
        sub = hpa if job == "hpa" else prot[prot["set"] == job]
        want_accs = list(sub["acc"])
        want_len = [len(common.cut(s)) for s in sub["seq"]]
        if summary.get("limit"):
            want_accs, want_len = want_accs[:summary["limit"]], want_len[:summary["limit"]]
        accs, lens, pooled = [], [], {"mean_all": [], "mean_first30": [], "mean_last10": []}
        for i in range(info["shards"]):
            meta = np.load(os.path.join(base, job, "shard_%05d_meta.npz" % i))
            t0 = time.time()
            res = np.load(os.path.join(base, job, "shard_%05d.npy" % i))
            read_s += time.time() - t0
            read_bytes += res.nbytes
            if res.dtype != np.float16 or res.shape[0] != meta["offsets"][-1]:
                raise SystemExit("%s shard %d: bad shape or type" % (job, i))
            if not np.isfinite(res).all():
                raise SystemExit("%s shard %d: non-finite values" % (job, i))
            accs += list(meta["accs"])
            lens += list(np.diff(meta["offsets"]))
            for k in pooled:
                pooled[k].append(meta[k])
            del res
        if accs != want_accs or [int(x) for x in lens] != want_len:
            raise SystemExit("%s: accessions or lengths differ from the table" % job)
        np.savez(os.path.join(base, "pooled_%s.npz" % job), accs=np.array(accs),
                 **{k: np.concatenate(v) for k, v in pooled.items()})
        report["jobs"][job] = {"proteins": len(accs), "residues": int(sum(lens))}
        print("%-6s ok  %5d proteins  %8d residues" % (job, len(accs), sum(lens)), flush=True)
    report.update({k: summary[k] for k in ("compute_minutes", "residues", "disk_gb", "threads")
                   if k in summary})
    report["residues_per_second"] = round(summary["residues"] /
                                          max(summary["compute_minutes"] * 60, 1e-9))
    report["residue_file_read_gb_per_s"] = round(read_bytes / 1e9 / max(read_s, 1e-9), 2)
    path = args.report or os.path.join(V.ensure(V.RES), "embedding_report_%s.json" % args.model)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print("report: %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
