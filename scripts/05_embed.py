"""Compute ESM-2 embeddings once and write them to disk, shard by shard.

    python scripts/05_embed.py                      # all jobs, stops after --max-minutes
    python scripts/05_embed.py --max-minutes 20     # run again to continue where it stopped
    python scripts/05_embed.py --status             # what is done, what is left

Jobs: train, val, test, hard, cn, and the three deletion variants of the test set
(test:N30, test:M30, test:C30; see common.model_variant). For each protein the last-layer
hidden states are kept per residue (BOS/EOS dropped), stored as float16. Two pooled vectors
are computed from the float32 states before the cast: the mean over all residues and the mean
over the first 30. For the training set, per-dimension sums over all residues are kept so the
standardisation of the analysis plan can be computed without reading the residues again
(standardising is affine per dimension, so standardised pooled = standardised residues pooled).

Per shard of the output directory:
  <job>/shard_00012.npy        float16 [residues, hidden]
  <job>/shard_00012_meta.npz   offsets, pooled means, seconds, sums; written last = shard done
A shard is skipped when its meta file exists, so the script can be stopped at any time
(only the shard in progress is lost) and restarted.
"""

import torch  # first: on this machine pandas/pyarrow before torch breaks torch's DLL load

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
from transformers import EsmModel, EsmTokenizer  # noqa: E402

import common  # noqa: E402

JOBS = ["train", "val", "test", "hard", "cn", "test:N30", "test:M30", "test:C30"]
FIRST = 30


def job_sequences(df, job):
    s, _, variant = job.partition(":")
    sub = df[df["set"] == s]
    variant = variant or "full"
    return list(sub["acc"]), [common.model_variant(q, variant) for q in sub["seq"]]


def shard_paths(out, job, i):
    d = os.path.join(out, job.replace(":", "_"))
    return d, os.path.join(d, "shard_%05d.npy" % i), os.path.join(d, "shard_%05d_meta.npz" % i)


def save_atomic(path, writer):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        writer(fh)
    os.replace(tmp, path)


def status(df, out, shard_size, limit):
    rows = []
    for job in JOBS:
        accs, seqs = job_sequences(df, job)
        if limit:
            accs, seqs = accs[:limit], seqs[:limit]
        n_shards = (len(accs) + shard_size - 1) // shard_size
        done = sum(os.path.exists(shard_paths(out, job, i)[2]) for i in range(n_shards))
        left = sum(len(q) for i in range(n_shards)
                   if not os.path.exists(shard_paths(out, job, i)[2])
                   for q in seqs[i * shard_size:(i + 1) * shard_size])
        rows.append((job, len(accs), n_shards, done, left))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2_t12_35M_UR50D")
    ap.add_argument("--out", default=None, help="default data/embeddings/<model>")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=20.0)
    ap.add_argument("--shard-size", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="first N proteins per job (smoke test)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    out = args.out or os.path.join(common.ROOT, "data", "embeddings", args.model)
    df = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))

    if args.status:
        for job, n, ns, done, left in status(df, out, args.shard_size, args.limit):
            print("%-10s %5d proteins  %3d/%3d shards done  %8d residues left"
                  % (job, n, done, ns, left))
        return 0

    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(args.threads)
    path = os.path.join(common.ROOT, "models", args.model)
    tok = EsmTokenizer.from_pretrained(path)
    model = EsmModel.from_pretrained(path, add_pooling_layer=False).eval()
    hidden = model.config.hidden_size

    t_start = time.time()
    budget = args.max_minutes * 60
    stopped_early = False
    for job in JOBS:
        accs, seqs = job_sequences(df, job)
        if args.limit:
            accs, seqs = accs[:args.limit], seqs[:args.limit]
        n_shards = (len(accs) + args.shard_size - 1) // args.shard_size
        for i in range(n_shards):
            d, res_path, meta_path = shard_paths(out, job, i)
            if os.path.exists(meta_path):
                continue
            if time.time() - t_start > budget:
                stopped_early = True
                break
            os.makedirs(d, exist_ok=True)
            chunk = seqs[i * args.shard_size:(i + 1) * args.shard_size]
            t0 = time.time()
            parts, mean_all, mean_first = [], [], []
            sums = np.zeros(hidden, np.float64)
            sumsq = np.zeros(hidden, np.float64)
            with torch.inference_mode():
                for q in chunk:
                    enc = tok(q, return_tensors="pt")
                    h = model(**enc).last_hidden_state[0, 1:-1]
                    if h.shape[0] != len(q) or not torch.isfinite(h).all():
                        raise SystemExit("bad output for a protein in %s shard %d" % (job, i))
                    h64 = h.double()
                    mean_all.append(h.mean(0).numpy())
                    mean_first.append(h[:FIRST].mean(0).numpy())
                    if job == "train":
                        sums += h64.sum(0).numpy()
                        sumsq += (h64 ** 2).sum(0).numpy()
                    parts.append(h.to(torch.float16).numpy())
            residues = np.concatenate(parts)
            offsets = np.cumsum([0] + [len(q) for q in chunk]).astype(np.int64)
            secs = time.time() - t0
            save_atomic(res_path, lambda fh: np.save(fh, residues))
            save_atomic(meta_path, lambda fh: np.savez(
                fh, offsets=offsets, accs=np.array(accs[i * args.shard_size:
                                                        (i + 1) * args.shard_size]),
                mean_all=np.stack(mean_all).astype(np.float32),
                mean_first30=np.stack(mean_first).astype(np.float32),
                train_sum=sums, train_sumsq=sumsq, train_count=np.int64(
                    len(residues) if job == "train" else 0),
                seconds=np.float64(secs), threads=np.int64(args.threads)))
            mem = proc.memory_info()
            print("%-10s shard %3d/%3d  %4d proteins  %7d residues  %6.1f s  peak %4d MB"
                  % (job, i + 1, n_shards, len(chunk), len(residues), secs,
                     getattr(mem, "peak_wset", mem.rss) / 1e6), flush=True)
        if stopped_early:
            break

    rows = status(df, out, args.shard_size, args.limit)
    complete = all(done == ns for _, _, ns, done, _ in rows)
    left = sum(r[4] for r in rows)
    print("%s after %.1f min; %d residues left" %
          ("complete" if complete else "stopped at the time budget",
           (time.time() - t_start) / 60, left), flush=True)
    if complete:
        write_summary(out, args, rows)
    return 0


def write_summary(out, args, rows):
    """Totals over all shards: compute time, residues, disk, and the training-residue moments."""
    total_s, total_res, disk = 0.0, 0, 0
    s = ss = None
    count = 0
    for job, _, ns, _, _ in rows:
        for i in range(ns):
            _, res_path, meta_path = shard_paths(out, job, i)
            m = np.load(meta_path)
            total_s += float(m["seconds"])
            total_res += int(m["offsets"][-1])
            disk += os.path.getsize(res_path) + os.path.getsize(meta_path)
            if job == "train":
                s = m["train_sum"] if s is None else s + m["train_sum"]
                ss = m["train_sumsq"] if ss is None else ss + m["train_sumsq"]
                count += int(m["train_count"])
    mean = s / count
    sd = np.sqrt(np.maximum(ss / count - mean ** 2, 0))
    np.savez(os.path.join(out, "train_residue_moments.npz"), mean=mean.astype(np.float32),
             sd=sd.astype(np.float32), count=np.int64(count))
    summary = {"model": args.model, "shard_size": args.shard_size, "limit": args.limit,
               "jobs": {job: {"proteins": n, "shards": ns} for job, n, ns, _, _ in rows},
               "compute_minutes": round(total_s / 60, 1), "residues": total_res,
               "disk_gb": round(disk / 1e9, 2), "train_residues": count}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
