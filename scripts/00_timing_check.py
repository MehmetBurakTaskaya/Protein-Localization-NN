"""Load an ESM-2 checkpoint and time it on a small sample, before the real embedding run.

    python scripts/00_timing_check.py --model esm2_t12_35M_UR50D --n 30 --threads 8

The sample is drawn from the training proteins, spread over the length distribution. Time per
protein is fitted as a*L + b*L^2 (the attention term) and extrapolated to the whole dataset.
Nothing is written except results/timing_<model>.json; no embedding is kept.
"""

import torch  # first: on this machine pandas/pyarrow before torch breaks torch's DLL load

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import psutil
from transformers import EsmModel, EsmTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_RES = 1022  # ESM-2 positions 1026 minus BOS/EOS, as in the ESM-2 code


def load_inspect():
    spec = importlib.util.spec_from_file_location(
        "inspect_data", os.path.join(ROOT, "scripts", "03_inspect_data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2_t12_35M_UR50D")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(args.threads)

    ins = load_inspect()
    rows = ins.parse(ins.read_fasta(os.path.join(ROOT, "data", "raw", "deeploc1",
                                                 "deeploc_data.fasta")))
    rows = [r for r in rows if r["flag"] != "test" and r["loc"] != "Cytoplasm-Nucleus"]
    order = np.argsort([len(r["seq"]) for r in rows])
    picks = order[np.linspace(0, len(order) - 1, args.n).astype(int)]
    sample = [rows[i]["seq"] for i in picks]

    path = os.path.join(ROOT, "models", args.model)
    t0 = time.time()
    tok = EsmTokenizer.from_pretrained(path)
    model = EsmModel.from_pretrained(path, add_pooling_layer=False).eval()
    load_s = time.time() - t0

    lengths, secs = [], []
    with torch.inference_mode():
        for seq in sample:
            s = seq if len(seq) <= MAX_RES else seq[:MAX_RES // 2] + seq[-MAX_RES // 2:]
            enc = tok(s, return_tensors="pt")
            t = time.time()
            h = model(**enc).last_hidden_state[0, 1:-1]
            secs.append(time.time() - t)
            lengths.append(len(s))
            assert h.shape == (len(s), model.config.hidden_size)
            assert torch.isfinite(h).all()

    L, T = np.array(lengths, float), np.array(secs)
    coef, *_ = np.linalg.lstsq(np.c_[L, L ** 2], T, rcond=None)
    allL = np.array([min(len(r["seq"]), MAX_RES) for r in ins.parse(ins.read_fasta(
        os.path.join(ROOT, "data", "raw", "deeploc1", "deeploc_data.fasta")))
        if r["loc"] != "Cytoplasm-Nucleus"], float)
    total_min = float((coef[0] * allL + coef[1] * allL ** 2).sum() / 60)
    mem = proc.memory_info()
    out = {
        "model": args.model, "threads": args.threads, "n": len(sample),
        "hidden_size": model.config.hidden_size, "load_seconds": round(load_s, 2),
        "lengths": [int(x) for x in L], "seconds": [round(x, 3) for x in T],
        "fit_seconds_per_residue_and_residue_sq": [float(c) for c in coef],
        "predicted_minutes_all_13858_proteins": round(total_min, 1),
        "residues_all_after_cut": int(allL.sum()),
        "per_residue_store_gb_float16": round(allL.sum() * model.config.hidden_size * 2 / 1e9, 2),
        "peak_working_set_mb": round(getattr(mem, "peak_wset", mem.rss) / 1e6),
    }
    with open(os.path.join(ROOT, "results", "timing_%s.json" % args.model), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("lengths", "seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
