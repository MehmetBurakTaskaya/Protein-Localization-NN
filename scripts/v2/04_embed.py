"""Version 2 embeddings, shard by shard, resumable (the same scheme as scripts/05_embed.py).

    python scripts/v2/04_embed.py --model esm2_t33_650M_UR50D --threads 16 --max-minutes 20
    python scripts/v2/04_embed.py --model esm2_t12_35M_UR50D --jobs hpa
    python scripts/v2/04_embed.py --model ... --status

Jobs: train, val, test, hard (from the version 1 protein table) and hpa (the HPA table). For each
protein the last-layer states are kept per residue as float16, and three pooled vectors are computed
from the float32 states: the mean over all residues, over the first 30 and over the last 10.
Output: data/embeddings_v2/<model>/<job>/shard_NNNNN.npy and _meta.npz; a shard whose meta file
exists is skipped, so the script can be stopped and restarted at any time.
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

import v2common as V  # noqa: E402

common = V.common
FIRST = 30


def load_jobs(names, limit):
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    hpa = pd.read_parquet(V.HPA_TABLE)
    jobs = {}
    for name in names:
        sub = hpa if name == "hpa" else prot[prot["set"] == name]
        accs, seqs = list(sub["acc"]), [common.cut(s) for s in sub["seq"]]
        jobs[name] = (accs[:limit], seqs[:limit]) if limit else (accs, seqs)
    return jobs


def paths(out, job, i):
    d = os.path.join(out, job)
    return d, os.path.join(d, "shard_%05d.npy" % i), os.path.join(d, "shard_%05d_meta.npz" % i)


def save_atomic(path, writer):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        writer(fh)
    os.replace(tmp, path)


def status(jobs, out, size):
    rows = []
    for job, (accs, seqs) in jobs.items():
        n = (len(accs) + size - 1) // size
        done = [os.path.exists(paths(out, job, i)[2]) for i in range(n)]
        left = sum(len(q) for i in range(n) if not done[i] for q in seqs[i * size:(i + 1) * size])
        rows.append((job, len(accs), n, sum(done), left))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(V.MODELS))
    ap.add_argument("--jobs", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=20.0)
    ap.add_argument("--shard-size", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    names = args.jobs or (["hpa"] if args.model == V.V1_MODEL
                          else ["train", "val", "test", "hard", "hpa"])
    out = args.out or os.path.join(V.EMB, args.model)
    jobs = load_jobs(names, args.limit)
    if args.status:
        for job, n, ns, done, left in status(jobs, out, args.shard_size):
            print("%-6s %5d proteins  %3d/%3d shards done  %8d residues left"
                  % (job, n, done, ns, left))
        return 0

    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(args.threads)
    path = os.path.join(common.ROOT, "models", args.model)
    tok = EsmTokenizer.from_pretrained(path)
    model = EsmModel.from_pretrained(path, add_pooling_layer=False).eval()
    hidden = model.config.hidden_size

    t_start, stopped = time.time(), False
    for job, (accs, seqs) in jobs.items():
        n_shards = (len(accs) + args.shard_size - 1) // args.shard_size
        for i in range(n_shards):
            d, res_path, meta_path = paths(out, job, i)
            if os.path.exists(meta_path):
                continue
            if time.time() - t_start > args.max_minutes * 60:
                stopped = True
                break
            os.makedirs(d, exist_ok=True)
            chunk = seqs[i * args.shard_size:(i + 1) * args.shard_size]
            t0 = time.time()
            parts, m_all, m_first, m_last = [], [], [], []
            sums, sumsq = np.zeros(hidden), np.zeros(hidden)
            with torch.inference_mode():
                for q in chunk:
                    h = model(**tok(q, return_tensors="pt")).last_hidden_state[0, 1:-1]
                    if h.shape[0] != len(q) or not torch.isfinite(h).all():
                        raise SystemExit("bad output in %s shard %d" % (job, i))
                    m_all.append(h.mean(0).numpy())
                    m_first.append(h[:FIRST].mean(0).numpy())
                    m_last.append(h[-V.LAST:].mean(0).numpy())
                    if job == "train":
                        h64 = h.double()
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
                mean_all=np.stack(m_all).astype(np.float32),
                mean_first30=np.stack(m_first).astype(np.float32),
                mean_last10=np.stack(m_last).astype(np.float32),
                train_sum=sums, train_sumsq=sumsq,
                train_count=np.int64(len(residues) if job == "train" else 0),
                seconds=np.float64(secs), threads=np.int64(args.threads)))
            mem = proc.memory_info()
            print("%-6s shard %3d/%3d  %4d proteins  %7d residues  %6.1f s  peak %5d MB"
                  % (job, i + 1, n_shards, len(chunk), len(residues), secs,
                     getattr(mem, "peak_wset", mem.rss) / 1e6), flush=True)
        if stopped:
            break

    rows = status(jobs, out, args.shard_size)
    complete = all(done == ns for _, _, ns, done, _ in rows)
    print("%s after %.1f min; %d residues left" % (
        "complete" if complete else "stopped at the time budget",
        (time.time() - t_start) / 60, sum(r[4] for r in rows)), flush=True)
    if complete:
        write_summary(out, args, rows)
    return 0


def write_summary(out, args, rows):
    total_s, total_res, disk, count = 0.0, 0, 0, 0
    s = ss = None
    for job, _, ns, _, _ in rows:
        for i in range(ns):
            _, res_path, meta_path = paths(out, job, i)
            m = np.load(meta_path)
            total_s += float(m["seconds"])
            total_res += int(m["offsets"][-1])
            disk += os.path.getsize(res_path) + os.path.getsize(meta_path)
            if job == "train":
                s = m["train_sum"] if s is None else s + m["train_sum"]
                ss = m["train_sumsq"] if ss is None else ss + m["train_sumsq"]
                count += int(m["train_count"])
    if count:
        mean = s / count
        sd = np.sqrt(np.maximum(ss / count - mean ** 2, 0))
        np.savez(os.path.join(out, "train_residue_moments.npz"), mean=mean.astype(np.float32),
                 sd=sd.astype(np.float32), count=np.int64(count))
    summary = {"model": args.model, "shard_size": args.shard_size, "limit": args.limit,
               "threads": args.threads,
               "jobs": {job: {"proteins": n, "shards": ns} for job, n, ns, _, _ in rows},
               "compute_minutes": round(total_s / 60, 1), "residues": total_res,
               "disk_gb": round(disk / 1e9, 2), "train_residues": count}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
