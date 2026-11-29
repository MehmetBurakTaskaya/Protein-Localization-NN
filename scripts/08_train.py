"""Train the classifier heads on frozen ESM-2 embeddings, as fixed in the analysis plan.

    python scripts/08_train.py --pooling a --select           4 settings, seed 1337, choose on val
    python scripts/08_train.py --pooling a --seeds 1338 1339  the chosen setting, two more seeds
    python scripts/08_train.py --pooling c --select --max-minutes 20   stops safely, rerun resumes

Poolings (embeddings standardised per dimension with the training-residue mean and sd first):
  a  mean over all residues                                            480 inputs
  b  a, concatenated with the mean over the first 30 residues          960 inputs
  c  learned attention: score_i = q.h_i + b, softmax over the residues, weighted sum   480
Head: Linear(d, 256) - ReLU - Dropout - Linear(256, 10). AdamW, weight decay 0.01, batch 64,
unweighted cross-entropy. Early stopping on validation loss, patience 20, at most 200 epochs;
the weights of the best validation-loss epoch are kept. The setting with the highest validation
Q10 wins (ties: lower validation loss). Only train and validation are read here.

Each epoch writes a checkpoint, so an interrupted run loses at most one epoch.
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

import common  # noqa: E402

MODEL = "esm2_t12_35M_UR50D"
EMB = os.path.join(common.ROOT, "data", "embeddings", MODEL)
DIRS = {"records": os.path.join(common.ROOT, "results", "training"),
        "models": os.path.join(common.ROOT, "results", "models"),
        "checkpoints": os.path.join(common.ROOT, "data", "checkpoints")}

GRID = [(1e-3, 0.25), (1e-3, 0.5), (3e-4, 0.25), (3e-4, 0.5)]
SELECT_SEED = 1337
HIDDEN, BATCH, WD, PATIENCE, MAX_EPOCHS = 256, 64, 0.01, 20, 200


class Head(torch.nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, HIDDEN), torch.nn.ReLU(),
                                       torch.nn.Dropout(dropout),
                                       torch.nn.Linear(HIDDEN, len(common.CLASSES)))

    def forward(self, x):
        return self.net(x)


class AttentionHead(torch.nn.Module):
    """Pooling (c): one learned query vector over standardised residue embeddings."""

    def __init__(self, d, dropout):
        super().__init__()
        self.score = torch.nn.Linear(d, 1)
        self.head = Head(d, dropout)

    def weights(self, x, mask):
        s = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        return torch.softmax(s, dim=1)

    def forward(self, x, mask):
        a = self.weights(x, mask)
        return self.head(torch.einsum("bl,bld->bd", a, x))


def labels_for(accs):
    df = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    return df.set_index("acc").loc[list(accs), "label_idx"].values.astype(np.int64)


def moments():
    m = np.load(os.path.join(EMB, "train_residue_moments.npz"))
    return m["mean"].astype(np.float32), m["sd"].astype(np.float32)


class Pooled:
    """Pooling (a) or (b): fixed vectors, held in memory."""

    def __init__(self, job, pooling):
        p = np.load(os.path.join(EMB, "pooled_%s.npz" % job))
        mu, sd = moments()
        x = (p["mean_all"] - mu) / sd
        if pooling == "b":
            x = np.concatenate([x, (p["mean_first30"] - mu) / sd], axis=1)
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(labels_for(p["accs"]))
        self.n, self.d = self.x.shape
        self.eval_batch = 1024

    def batch(self, idx):
        return (self.x[idx],), self.y[idx]


class Residues:
    """Pooling (c): per-residue float16 shards, read through memory maps batch by batch."""

    def __init__(self, job):
        d = os.path.join(EMB, job)
        summary = json.load(open(os.path.join(EMB, "summary.json"), encoding="utf-8"))
        self.shards, loc, accs = [], [], []
        key = job.replace("_", ":", 1) if job.startswith("test_") else job  # dir test_N30
        for i in range(summary["jobs"][key]["shards"]):
            meta = np.load(os.path.join(d, "shard_%05d_meta.npz" % i))
            self.shards.append(np.load(os.path.join(d, "shard_%05d.npy" % i), mmap_mode="r"))
            off = meta["offsets"]
            loc += [(i, off[k], off[k + 1]) for k in range(len(off) - 1)]
            accs += list(meta["accs"])
        self.loc = loc
        mu, sd = moments()
        self.mu, self.sd = torch.from_numpy(mu), torch.from_numpy(sd)
        self.y = torch.from_numpy(labels_for(accs))
        self.n, self.d = len(loc), len(mu)
        self.eval_batch = 32  # a padded batch of 32 x 1022 x 480 float32 is 63 MB
        self.lengths = torch.tensor([b - a for _, a, b in loc])

    def batch(self, idx):
        parts = [self.shards[s][a:b] for s, a, b in (self.loc[int(i)] for i in idx)]
        lmax = max(len(p) for p in parts)
        x = torch.zeros(len(parts), lmax, self.d)
        mask = torch.zeros(len(parts), lmax, dtype=torch.bool)
        for k, p in enumerate(parts):
            x[k, :len(p)] = torch.from_numpy(np.asarray(p, dtype=np.float32))
            mask[k, :len(p)] = True
        x.sub_(self.mu).div_(self.sd).masked_fill_(~mask.unsqueeze(-1), 0.0)  # in place: memory
        return (x, mask), self.y[idx]


def epoch_batches(data, gen):
    """Shuffled mini-batches of BATCH proteins.

    For per-residue input (pooling c) a random batch of 64 almost always holds one protein of
    1,022 residues, so every batch would be padded to full length. Proteins are therefore
    shuffled, cut into chunks of 16 batches, sorted by length inside each chunk, and the
    resulting batches shuffled again: batches stay random but hold similar lengths.
    """
    perm = torch.randperm(data.n, generator=gen)
    lengths = getattr(data, "lengths", None)
    if lengths is None:
        return [perm[s:s + BATCH] for s in range(0, data.n, BATCH)]
    out, chunk = [], BATCH * 16
    for s in range(0, data.n, chunk):
        c = perm[s:s + chunk]
        c = c[torch.argsort(lengths[c], stable=True)]
        out += [c[i:i + BATCH] for i in range(0, len(c), BATCH)]
    return [out[int(i)] for i in torch.randperm(len(out), generator=gen)]


def evaluate(model, data):
    model.eval()
    loss, correct = 0.0, 0
    lengths = getattr(data, "lengths", None)
    order = torch.argsort(lengths) if lengths is not None else torch.arange(data.n)
    with torch.inference_mode():
        for start in range(0, data.n, data.eval_batch):
            idx = order[start:start + data.eval_batch]
            inputs, y = data.batch(idx)
            out = model(*inputs)
            loss += torch.nn.functional.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
    return loss / data.n, correct / data.n


def tag(pooling, lr, dropout, seed):
    return "%s_lr%g_do%g_seed%d" % (pooling, lr, dropout, seed)


def train_one(pooling, lr, dropout, seed, train, val, budget_end, max_epochs=MAX_EPOCHS):
    """Train (or resume) one run. Returns its record, or None if the time budget ran out."""
    name = tag(pooling, lr, dropout, seed)
    record_path = os.path.join(DIRS["records"], name + ".json")
    if os.path.exists(record_path):
        return json.load(open(record_path, encoding="utf-8"))
    os.makedirs(DIRS["checkpoints"], exist_ok=True)
    ckpt_path = os.path.join(DIRS["checkpoints"], name + ".pt")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (AttentionHead if pooling == "c" else Head)(train.d, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed)
    state = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "since": 0, "history": []}
    best_weights = None
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        torch.set_rng_state(ck["rng"])
        state, best_weights = ck["state"], ck["best"]
        print("  resumed %s at epoch %d" % (name, state["epoch"]), flush=True)

    proc = psutil.Process()
    while state["epoch"] < max_epochs and state["since"] < PATIENCE:
        if budget_end is not None and time.time() > budget_end:
            return None
        t0 = time.time()
        model.train()
        total = 0.0
        for idx in epoch_batches(train, gen):
            inputs, y = train.batch(idx)
            loss = torch.nn.functional.cross_entropy(model(*inputs), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        vloss, vacc = evaluate(model, val)
        state["epoch"] += 1
        if vloss < state["best_loss"]:
            state.update(best_loss=vloss, best_epoch=state["epoch"], since=0)
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            state["since"] += 1
        secs = time.time() - t0
        state["history"].append({"epoch": state["epoch"], "train_loss": total / train.n,
                                 "val_loss": vloss, "val_q10": vacc, "seconds": round(secs, 2)})
        if pooling == "c" or state["epoch"] % 20 == 0:
            mem = proc.memory_info()
            print("  %s epoch %3d  train %.4f  val %.4f  val Q10 %.4f  %.1f s  %d MB"
                  % (name, state["epoch"], total / train.n, vloss, vacc, secs,
                     getattr(mem, "peak_wset", mem.rss) / 1e6), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                    "rng": torch.get_rng_state(), "state": state, "best": best_weights},
                   ckpt_path)

    model.load_state_dict(best_weights)
    vloss, vacc = evaluate(model, val)
    os.makedirs(DIRS["models"], exist_ok=True)
    torch.save(model.state_dict(), os.path.join(DIRS["models"], "head_%s.pt" % name))
    record = {"pooling": pooling, "lr": lr, "dropout": dropout, "seed": seed,
              "epochs_run": state["epoch"], "best_epoch": state["best_epoch"],
              "stopped_by": "patience" if state["since"] >= PATIENCE else "max_epochs",
              "val_loss": vloss, "val_q10": vacc,
              "seconds": round(sum(h["seconds"] for h in state["history"]), 1),
              "history": state["history"]}
    os.makedirs(DIRS["records"], exist_ok=True)
    with open(record_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")
    os.remove(ckpt_path)
    print("%s: best epoch %d of %d, val Q10 %.4f, val loss %.4f, %.0f s"
          % (name, state["best_epoch"], state["epoch"], vacc, vloss, record["seconds"]),
          flush=True)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooling", choices=["a", "b", "c"], required=True)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--time-epochs", type=int, default=0,
                    help="timing only: run this many epochs of the first setting into a "
                         "scratch name, report seconds per epoch, keep nothing")
    args = ap.parse_args()

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(args.threads)
    if args.pooling == "c":
        train, val = Residues("train"), Residues("val")
    else:
        train, val = Pooled("train", args.pooling), Pooled("val", args.pooling)
    budget_end = time.time() + args.max_minutes * 60 if args.max_minutes else None

    if args.time_epochs:
        lr, do = GRID[0]
        scratch = os.path.join(common.ROOT, "data", "timing_scratch")
        DIRS.update(records=scratch, models=scratch, checkpoints=scratch)
        t0 = time.time()
        rec = train_one(args.pooling, lr, do, 0, train, val, None, max_epochs=args.time_epochs)
        per = rec["seconds"] / rec["epochs_run"]
        print("timing: %.1f s per epoch (%d epochs, %.0f s wall)"
              % (per, rec["epochs_run"], time.time() - t0))
        for f in os.listdir(scratch):
            os.remove(os.path.join(scratch, f))
        os.rmdir(scratch)
        return 0

    sel_path = os.path.join(DIRS["records"], "selection_%s.json" % args.pooling)
    if args.select:
        recs = []
        for lr, do in GRID:
            rec = train_one(args.pooling, lr, do, SELECT_SEED, train, val, budget_end)
            if rec is None:
                print("stopped at the time budget; run again to continue")
                return 0
            recs.append(rec)
        best = max(recs, key=lambda r: (r["val_q10"], -r["val_loss"]))
        sel = {"pooling": args.pooling, "chosen": {"lr": best["lr"], "dropout": best["dropout"]},
               "settings": [{k: r[k] for k in ("lr", "dropout", "val_q10", "val_loss",
                                                "best_epoch", "epochs_run", "seconds")}
                            for r in recs]}
        with open(sel_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(sel, fh, indent=2)
            fh.write("\n")
        print("chosen for %s: lr %g, dropout %g (val Q10 %.4f)"
              % (args.pooling, best["lr"], best["dropout"], best["val_q10"]))
    if args.seeds:
        sel = json.load(open(sel_path, encoding="utf-8"))["chosen"]
        for seed in args.seeds:
            rec = train_one(args.pooling, sel["lr"], sel["dropout"], seed, train, val, budget_end)
            if rec is None:
                print("stopped at the time budget; run again to continue")
                return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
