"""Apply the model rule of the version 2 plan and record the choice in results/v2/model_choice.json.

    python scripts/v2/00_choose_model.py --threads 16

The 650M model is timed on 30 training proteins spread over the length distribution; time per
protein is fitted as a*L + b*L^2 and extrapolated to every protein that version 2 embeds (training,
validation, setDeepLoc, setHARD, HPA). If the estimate exceeds 10 hours, or the model cannot be
loaded, the 150M model is used instead. Nothing is kept but the JSON file.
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
LIMIT_HOURS = 10.0
PRIMARY, FALLBACK = "esm2_t33_650M_UR50D", "esm2_t30_150M_UR50D"


def lengths_to_embed():
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    hpa = pd.read_parquet(V.HPA_TABLE)
    L = list(prot[prot["set"].isin(["train", "val", "test", "hard"])]["model_length"])
    return np.array(L + list(hpa["model_length"]), float)


def time_model(name, threads, n=30):
    torch.set_num_threads(threads)
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    seqs = [common.cut(s) for s in prot[prot["set"] == "train"]["seq"]]
    order = np.argsort([len(s) for s in seqs])
    sample = [seqs[i] for i in order[np.linspace(0, len(order) - 1, n).astype(int)]]
    path = os.path.join(common.ROOT, "models", name)
    proc = psutil.Process()
    t0 = time.time()
    tok = EsmTokenizer.from_pretrained(path)
    model = EsmModel.from_pretrained(path, add_pooling_layer=False).eval()
    load_s = time.time() - t0
    L, T = [], []
    with torch.inference_mode():
        for s in sample:
            enc = tok(s, return_tensors="pt")
            t = time.time()
            model(**enc)
            T.append(time.time() - t)
            L.append(len(s))
    L, T = np.array(L, float), np.array(T)
    coef, *_ = np.linalg.lstsq(np.c_[L, L ** 2], T, rcond=None)
    allL = lengths_to_embed()
    hours = float((coef[0] * allL + coef[1] * allL ** 2).sum() / 3600)
    mem = proc.memory_info()
    return {"model": name, "threads": threads, "n": n, "load_seconds": round(load_s, 1),
            "seconds_per_protein_median": round(float(np.median(T)), 3),
            "residues_to_embed": int(allL.sum()),
            "estimated_hours": round(hours, 2),
            "peak_working_set_mb": round(getattr(mem, "peak_wset", mem.rss) / 1e6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    record = {"rule": "650M unless the estimate exceeds %.0f h with %d threads or the model "
                      "cannot be loaded; then 150M" % (LIMIT_HOURS, args.threads),
              "measured": time.strftime("%Y-%m-%d %H:%M")}
    try:
        t = time_model(PRIMARY, args.threads)
        record["timing_650M"] = t
        ok = t["estimated_hours"] <= LIMIT_HOURS
    except (MemoryError, RuntimeError) as e:
        record["timing_650M"] = {"error": repr(e)[:300]}
        ok = False
    record["chosen"] = PRIMARY if ok else FALLBACK
    os.makedirs(V.RES, exist_ok=True)
    with open(os.path.join(V.RES, "model_choice.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(record, fh, indent=2)
        fh.write("\n")
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
