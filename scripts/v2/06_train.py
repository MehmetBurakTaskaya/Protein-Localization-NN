"""Version 2 heads on frozen embeddings of the larger ESM-2 model.

    python scripts/v2/06_train.py --variant c --select --seeds 1338 1339 --threads 16 --max-minutes 20
    python scripts/v2/06_train.py --variant a --select --seeds 1338 1339

Variants (inputs standardised with the training-residue mean and sd, as in version 1):
  c   attention pooling over the residues (primary)
  a   mean over all residues
  d   mean over all residues, concatenated with the mean over the last 10 (C-terminal window)
  af  as a, trained with focal loss (gamma 2) instead of cross-entropy
The head, search grid, early stopping and seeds are those of version 1 (scripts/08_train.py, whose
model classes and batching are reused). For the focal variant the validation loss that drives early
stopping is the focal loss.
"""

import torch  # first: on this machine pandas/pyarrow before torch breaks torch's DLL load

import argparse
import importlib.util
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

import v2common as V  # noqa: E402

common = V.common
spec = importlib.util.spec_from_file_location("train_v1", os.path.join(common.ROOT, "scripts",
                                                                       "08_train.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

GRID, SELECT_SEED = T.GRID, T.SELECT_SEED
BATCH, WD, PATIENCE, MAX_EPOCHS = T.BATCH, T.WD, T.PATIENCE, T.MAX_EPOCHS
GAMMA = 2.0
DIRS = {"records": os.path.join(V.RES, "training"), "models": os.path.join(V.RES, "models"),
        "checkpoints": os.path.join(common.ROOT, "data", "checkpoints", "v2")}


def labels(accs):
    """Class index for version 1 proteins; -1 for HPA proteins (scored from their label sets)."""
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet")).set_index("acc")
    idx = prot["label_idx"].reindex(list(accs))
    return idx.fillna(-1).astype(np.int64).values  # int64: on Windows astype(int) is int32


def load_moments(path):
    m = np.load(path)
    return m["mean"].astype(np.float32), m["sd"].astype(np.float32)


class Pooled:
    def __init__(self, base, job, variant, moments):
        p = np.load(os.path.join(base, "pooled_%s.npz" % job))
        mu, sd = moments
        parts = [(p["mean_all"] - mu) / sd]
        if variant == "d":
            parts.append((p["mean_last10"] - mu) / sd)
        if variant == "b":
            parts.append((p["mean_first30"] - mu) / sd)
        self.x = torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32))
        self.accs = list(p["accs"])
        self.y = torch.from_numpy(labels(self.accs))
        self.n, self.d = self.x.shape
        self.eval_batch = 1024

    def batch(self, idx):
        return (self.x[idx],), self.y[idx]


class Residues:
    def __init__(self, base, job, moments):
        summary = json.load(open(os.path.join(base, "summary.json"), encoding="utf-8"))
        self.shards, self.loc, self.accs = [], [], []
        for i in range(summary["jobs"][job]["shards"]):
            meta = np.load(os.path.join(base, job, "shard_%05d_meta.npz" % i))
            self.shards.append(np.load(os.path.join(base, job, "shard_%05d.npy" % i),
                                       mmap_mode="r"))
            off = meta["offsets"]
            self.loc += [(i, off[k], off[k + 1]) for k in range(len(off) - 1)]
            self.accs += list(meta["accs"])
        mu, sd = moments
        self.mu, self.sd = torch.from_numpy(mu), torch.from_numpy(sd)
        self.y = torch.from_numpy(labels(self.accs))
        self.n, self.d = len(self.loc), len(mu)
        self.lengths = torch.tensor([b - a for _, a, b in self.loc])
        self.eval_batch = 16

    def batch(self, idx):
        parts = [self.shards[s][a:b] for s, a, b in (self.loc[int(i)] for i in idx)]
        lmax = max(len(p) for p in parts)
        x = torch.zeros(len(parts), lmax, self.d)
        mask = torch.zeros(len(parts), lmax, dtype=torch.bool)
        for k, p in enumerate(parts):
            x[k, :len(p)] = torch.from_numpy(np.asarray(p, dtype=np.float32))
            mask[k, :len(p)] = True
        x.sub_(self.mu).div_(self.sd).masked_fill_(~mask.unsqueeze(-1), 0.0)
        return (x, mask), self.y[idx]


def make_data(base, job, variant, moments):
    return Residues(base, job, moments) if variant == "c" else Pooled(base, job, variant, moments)


def make_head(variant, d, dropout):
    return (T.AttentionHead if variant == "c" else T.Head)(d, dropout)


def focal_loss(logits, y, gamma=GAMMA, reduction="mean"):
    logp = torch.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
    loss = -((1 - logp.exp()) ** gamma) * logp
    return loss.mean() if reduction == "mean" else loss.sum()


def loss_fn(variant):
    if variant == "af":
        return focal_loss
    return lambda logits, y, reduction="mean": torch.nn.functional.cross_entropy(
        logits, y, reduction=reduction)


def evaluate(model, data, lossf):
    model.eval()
    total, correct = 0.0, 0
    order = torch.argsort(data.lengths) if hasattr(data, "lengths") else torch.arange(data.n)
    with torch.inference_mode():
        for s in range(0, data.n, data.eval_batch):
            idx = order[s:s + data.eval_batch]
            inputs, y = data.batch(idx)
            out = model(*inputs)
            total += lossf(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
    return total / data.n, correct / data.n


def tag(model_name, variant, lr, dropout, seed):
    short = model_name.split("_")[2]
    return "%s_%s_lr%g_do%g_seed%d" % (short, variant, lr, dropout, seed)


def train_one(model_name, variant, lr, dropout, seed, train, val, budget_end):
    name = tag(model_name, variant, lr, dropout, seed)
    record_path = os.path.join(DIRS["records"], name + ".json")
    if os.path.exists(record_path):
        return json.load(open(record_path, encoding="utf-8"))
    os.makedirs(DIRS["checkpoints"], exist_ok=True)
    ckpt = os.path.join(DIRS["checkpoints"], name + ".pt")
    lossf = loss_fn(variant)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_head(variant, train.d, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed)
    state = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "since": 0, "history": []}
    best = None
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        torch.set_rng_state(ck["rng"])
        state, best = ck["state"], ck["best"]
        print("  resumed %s at epoch %d" % (name, state["epoch"]), flush=True)
    proc = psutil.Process()
    while state["epoch"] < MAX_EPOCHS and state["since"] < PATIENCE:
        if budget_end is not None and time.time() > budget_end:
            return None
        t0 = time.time()
        model.train()
        total = 0.0
        for idx in T.epoch_batches(train, gen):
            inputs, y = train.batch(idx)
            loss = lossf(model(*inputs), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        vloss, vacc = evaluate(model, val, lossf)
        state["epoch"] += 1
        if vloss < state["best_loss"]:
            state.update(best_loss=vloss, best_epoch=state["epoch"], since=0)
            best = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            state["since"] += 1
        secs = time.time() - t0
        state["history"].append({"epoch": state["epoch"], "train_loss": total / train.n,
                                 "val_loss": vloss, "val_q10": vacc, "seconds": round(secs, 2)})
        if variant == "c" or state["epoch"] % 20 == 0:
            mem = proc.memory_info()
            print("  %s epoch %3d  train %.4f  val %.4f  val Q10 %.4f  %.1f s  %d MB" % (
                name, state["epoch"], total / train.n, vloss, vacc, secs,
                getattr(mem, "peak_wset", mem.rss) / 1e6), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                    "rng": torch.get_rng_state(), "state": state, "best": best}, ckpt)
    model.load_state_dict(best)
    vloss, vacc = evaluate(model, val, lossf)
    os.makedirs(DIRS["models"], exist_ok=True)
    torch.save(model.state_dict(), os.path.join(DIRS["models"], "head_%s.pt" % name))
    record = {"model": model_name, "variant": variant, "lr": lr, "dropout": dropout, "seed": seed,
              "epochs_run": state["epoch"], "best_epoch": state["best_epoch"],
              "stopped_by": "patience" if state["since"] >= PATIENCE else "max_epochs",
              "val_loss": vloss, "val_q10": vacc,
              "seconds": round(sum(h["seconds"] for h in state["history"]), 1),
              "history": state["history"]}
    os.makedirs(DIRS["records"], exist_ok=True)
    with open(record_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")
    os.remove(ckpt)
    print("%s: best epoch %d of %d, val Q10 %.4f, val loss %.4f, %.0f s" % (
        name, state["best_epoch"], state["epoch"], vacc, vloss, record["seconds"]), flush=True)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2_t33_650M_UR50D")
    ap.add_argument("--variant", choices=["a", "c", "d", "af"], required=True)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--emb", default=None, help="embedding folder (default data/embeddings_v2/<model>)")
    ap.add_argument("--out", default=None, help="results folder (default results/v2)")
    args = ap.parse_args()
    if args.out:
        DIRS.update(records=os.path.join(args.out, "training"),
                    models=os.path.join(args.out, "models"),
                    checkpoints=os.path.join(args.out, "checkpoints"))
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(args.threads)
    base = args.emb or os.path.join(V.EMB, args.model)
    moments = load_moments(os.path.join(base, "train_residue_moments.npz"))
    train = make_data(base, "train", args.variant, moments)
    val = make_data(base, "val", args.variant, moments)
    budget_end = time.time() + args.max_minutes * 60 if args.max_minutes else None

    sel_path = os.path.join(DIRS["records"], "selection_%s.json" % args.variant)
    if args.select:
        recs = []
        for lr, do in GRID:
            rec = train_one(args.model, args.variant, lr, do, SELECT_SEED, train, val, budget_end)
            if rec is None:
                print("stopped at the time budget; run again to continue")
                return 0
            recs.append(rec)
        best = max(recs, key=lambda r: (r["val_q10"], -r["val_loss"]))
        sel = {"model": args.model, "variant": args.variant,
               "chosen": {"lr": best["lr"], "dropout": best["dropout"]},
               "settings": [{k: r[k] for k in ("lr", "dropout", "val_q10", "val_loss",
                                                "best_epoch", "epochs_run", "seconds")}
                            for r in recs]}
        os.makedirs(DIRS["records"], exist_ok=True)
        with open(sel_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(sel, fh, indent=2)
            fh.write("\n")
        print("chosen for %s: lr %g, dropout %g (val Q10 %.4f)" % (
            args.variant, best["lr"], best["dropout"], best["val_q10"]))
    if args.seeds:
        sel = json.load(open(sel_path, encoding="utf-8"))["chosen"]
        for seed in args.seeds:
            rec = train_one(args.model, args.variant, sel["lr"], sel["dropout"], seed, train, val,
                            budget_end)
            if rec is None:
                print("stopped at the time budget; run again to continue")
                return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
