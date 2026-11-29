"""The single evaluation of version 2: every version 2 model, and the version 1 heads on HPA.

    python scripts/v2/07_evaluate.py --dry-run   rehearsal on the validation set; keeps nothing
    python scripts/v2/07_evaluate.py             the one evaluation; refuses to run a second time

Version 2 models (larger ESM-2, chosen setting, seeds 1337-1339, and their 3-seed ensembles):
c (attention, primary), a (mean), d (mean + last 10), af (mean, focal loss). Version 1 heads
(ESM-2 35M; a, b, c) are scored on HPA with version 1's own standardisation.
Test sets: HPA (all 1,717 and the homology-cleaned 1,473), setDeepLoc and setHARD.

HPA labels are sets; a prediction is the one class with the highest probability. Metrics on HPA:
exact-match accuracy (prediction set equals label set; a class outside the eight HPA columns gives
an empty set), hit rate (top class among the true ones), Jaccard, micro- and macro-F1 over the eight
HPA columns, and MCC per HPA column.
"""

import torch  # first: on this machine pandas/pyarrow before torch breaks torch's DLL load

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2common as V  # noqa: E402
import v2reference as REF  # noqa: E402

common = V.common
SEEDS = [1337, 1338, 1339]
V2_VARIANTS = ["c", "a", "d", "af"]
V1_POOLINGS = ["a", "b", "c"]
BOOT_N, BOOT_SEED = 2000, 20261130
OUT_PRED = os.path.join(V.RES, "predictions")
OUT_METRICS = os.path.join(V.RES, "final_metrics.json")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TR = load("train_v2", os.path.join(V.V2_DIR, "06_train.py"))
EV1 = load("evaluate_v1", os.path.join(common.ROOT, "scripts", "09_evaluate.py"))


def predict(model, data):
    model.eval()
    probs = np.zeros((data.n, len(common.CLASSES)), np.float32)
    order = torch.argsort(data.lengths) if hasattr(data, "lengths") else torch.arange(data.n)
    with torch.inference_mode():
        for s in range(0, data.n, data.eval_batch):
            idx = order[s:s + data.eval_batch]
            inputs, _ = data.batch(idx)
            probs[idx.numpy()] = torch.softmax(model(*inputs), 1).numpy()
    return probs


def head_probs(base, job, variant, moments, state_path, dropout):
    data = TR.make_data(base, job, variant, moments)
    model = TR.make_head(variant, data.d, dropout)
    model.load_state_dict(torch.load(state_path, weights_only=True))
    return predict(model, data), data.accs


def hpa_metrics(Y, probs):
    """Y: n x 10 true label sets (0/1); probs: n x 10. Prediction = one class."""
    pred = probs.argmax(1)
    P = np.zeros_like(Y)
    P[np.arange(len(pred)), pred] = 1
    cols = V.HPA_CLASSES
    Yh, Ph = Y[:, cols], P[:, cols]
    exact = (Ph == Yh).all(1)
    hit = Y[np.arange(len(pred)), pred] == 1
    inter = (Yh & Ph).sum(1)
    union = (Yh | Ph).sum(1)
    tp, fp, fn = (Yh & Ph).sum(0), (~Yh.astype(bool) & Ph.astype(bool)).sum(0), \
        (Yh.astype(bool) & ~Ph.astype(bool)).sum(0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    out = {"n": int(len(Y)), "exact_match": float(exact.mean()), "hit_rate": float(hit.mean()),
           "jaccard": float(np.mean(inter / np.maximum(union, 1))),
           "micro_f1": float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)),
           "macro_f1": float(f1.mean()), "per_class": {}}
    n = len(Y)
    for j, k in enumerate(cols):
        t, p = Yh[:, j].astype(bool), Ph[:, j].astype(bool)
        # Python ints: on Windows, numpy sums of booleans are 32-bit and the product below overflows
        a, b, c = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        d = n - a - b - c
        den = np.sqrt(float((a + b) * (a + c) * (d + b) * (d + c)))
        out["per_class"][common.CLASSES[k]] = {
            "n": int(t.sum()), "f1": float(f1[j]),
            "sensitivity": float(a / (a + c)) if a + c else None,
            "mcc": float((a * d - b * c) / den) if den else None}
    return out, exact.astype(float)


def bootstrap(x_a, x_b, rng):
    n = len(x_a)
    d = np.array([x_b[i].mean() - x_a[i].mean() for i in
                  (rng.integers(0, n, n) for _ in range(BOOT_N))])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"difference": float(x_b.mean() - x_a.mean()), "ci95": [float(lo), float(hi)],
            "above_zero": bool(lo > 0), "differs": bool(lo > 0 or hi < 0)}


def collect(jobs, base2, v2_model, res, base1):
    """Probabilities of every model on every job. jobs: name -> (embedding job, kind)."""
    sel2 = {v: json.load(open(os.path.join(res, "training", "selection_%s.json" % v),
                              encoding="utf-8"))["chosen"] for v in V2_VARIANTS}
    mom2 = TR.load_moments(os.path.join(base2, "train_residue_moments.npz"))
    sel1 = {p: json.load(open(os.path.join(common.ROOT, "results", "training",
                                           "selection_%s.json" % p), encoding="utf-8"))["chosen"]
            for p in V1_POOLINGS}
    mom1 = TR.load_moments(os.path.join(common.ROOT, "data", "embeddings", V.V1_MODEL,
                                        "train_residue_moments.npz"))
    preds = {}
    for name, (emb_job, kind) in jobs.items():
        t0 = time.time()
        out, accs_ref = {}, None
        for v in V2_VARIANTS:
            s = sel2[v]
            for seed in SEEDS:
                path = os.path.join(res, "models", "head_%s.pt" % TR.tag(
                    v2_model, v, s["lr"], s["dropout"], seed))
                probs, accs = head_probs(base2, emb_job, v, mom2, path, s["dropout"])
                if accs_ref is None:
                    accs_ref = accs
                elif accs != accs_ref:
                    raise SystemExit("order differs in %s" % name)
                out["v2_%s_s%d" % (v, seed)] = probs
            out["v2_%s_ens" % v] = np.mean([out["v2_%s_s%d" % (v, s)] for s in SEEDS], axis=0)
        if kind == "hpa":
            for p in V1_POOLINGS:
                s = sel1[p]
                for seed in SEEDS:
                    path = os.path.join(common.ROOT, "results", "models", "head_%s_lr%g_do%g_seed%d.pt"
                                        % (p, s["lr"], s["dropout"], seed))
                    probs, accs = head_probs(base1, "hpa", p, mom1, path, s["dropout"])
                    if accs != accs_ref:
                        raise SystemExit("version 1 order differs on HPA")
                    out["v1_%s_s%d" % (p, seed)] = probs
                out["v1_%s_ens" % p] = np.mean([out["v1_%s_s%d" % (p, s)] for s in SEEDS], axis=0)
        preds[name] = {"accs": accs_ref, "out": out, "kind": kind}
        print("%-10s %5d proteins, %d model outputs, %.0f s" % (name, len(accs_ref), len(out),
                                                                time.time() - t0), flush=True)
    return preds, sel2


def model_groups(out):
    """Seed groups: prefix -> list of seed keys, e.g. 'v2_c' -> [v2_c_s1337, ...]."""
    groups = {}
    for k in out:
        if "_s1" in k:
            groups.setdefault(k.rsplit("_s", 1)[0], []).append(k)
    return groups


def summarise(preds, labels_of, hpa_table):
    rng = np.random.default_rng(BOOT_SEED)
    metrics = {}
    for name, p in preds.items():
        out = p["out"]
        if p["kind"] == "hpa":
            tab = hpa_table.set_index("acc").loc[p["accs"]]
            Y = tab[["y_" + c for c in common.CLASSES]].values.astype(np.int64)
            subsets = {"all": np.ones(len(tab), bool), "clean": tab["clean"].values.astype(bool)}
            jm = {}
            for sub, mask in subsets.items():
                models, exact = {}, {}
                for k, probs in out.items():
                    models[k], exact[k] = hpa_metrics(Y[mask], probs[mask])
                seeds = {}
                for g, keys in model_groups(out).items():
                    seeds[g] = {m: {"mean": float(np.mean([models[k][m] for k in keys])),
                                    "sd": float(np.std([models[k][m] for k in keys], ddof=1)),
                                    "seeds": [models[k][m] for k in keys]}
                                for m in ("exact_match", "hit_rate", "jaccard", "micro_f1",
                                          "macro_f1")}
                avg = {g: np.mean([exact[k] for k in keys], axis=0)
                       for g, keys in model_groups(out).items()}
                boot = {}
                if "v1_c" in avg:
                    boot["v2_c_minus_v1_c"] = bootstrap(avg["v1_c"], avg["v2_c"], rng)
                boot["v2_c_minus_v2_a"] = bootstrap(avg["v2_a"], avg["v2_c"], rng)
                jm[sub] = {"models": models, "seed_summary": seeds, "bootstrap": boot}
            metrics[name] = jm
        else:
            y = labels_of(p["accs"])
            models = {k: EV1.class_metrics(y, v.argmax(1)) for k, v in out.items()}
            seeds = {g: {m: {"mean": float(np.mean([models[k][m] for k in keys])),
                             "sd": float(np.std([models[k][m] for k in keys], ddof=1)),
                             "seeds": [models[k][m] for k in keys]}
                         for m in ("q10", "gorodkin", "macro_f1")}
                     for g, keys in model_groups(out).items()}
            metrics[name] = {"models": models, "seed_summary": seeds}
    return metrics


def write_outputs(preds, metrics, sel2, v2_model, pred_dir, metrics_path, started):
    os.makedirs(pred_dir, exist_ok=True)
    for name, p in preds.items():
        np.savez(os.path.join(pred_dir, "%s.npz" % name), accs=np.array(p["accs"]),
                 **{k: v.astype(np.float32) for k, v in p["out"].items()})
    hpa = metrics.get("hpa", {}).get("clean")
    doc = {"started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
           "model": v2_model, "settings": sel2, "jobs": metrics,
           "published_hpa": REF.HPA_PUBLISHED, "published_note": REF.NOTE}
    if hpa:
        boot = hpa["bootstrap"]["v2_c_minus_v1_c"]
        doc["main_claim"] = {
            "test": "HPA-clean exact-match accuracy, v2 (c) minus v1 (c), paired bootstrap",
            "difference": boot["difference"], "ci95": boot["ci95"],
            "verdict": "version 2 is better than version 1" if boot["above_zero"]
            else "no improvement could be shown"}
    with open(metrics_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")


def labels_from_table(accs):
    return TR.labels(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2_t33_650M_UR50D")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--emb", default=None, help="version 2 embeddings (default data/embeddings_v2/<model>)")
    ap.add_argument("--v1-emb", default=None, help="35M HPA embeddings (default data/embeddings_v2/esm2_t12_35M_UR50D)")
    ap.add_argument("--res", default=None, help="version 2 results folder (default results/v2)")
    ap.add_argument("--recompute-metrics", action="store_true",
                    help="recompute the metrics from the stored predictions (no model is run)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    base2 = args.emb or os.path.join(V.EMB, args.model)
    base1 = args.v1_emb or os.path.join(V.EMB, V.V1_MODEL)
    res = args.res or V.RES
    out_pred = os.path.join(res, "predictions")
    out_metrics = os.path.join(res, "final_metrics.json")
    hpa_table = pd.read_parquet(V.HPA_TABLE)

    if args.recompute_metrics:
        # Same jobs in the same order as the evaluation, so the bootstrap draws are the same.
        old = json.load(open(out_metrics, encoding="utf-8"))
        preds = {}
        for name, kind in [("hpa", "hpa"), ("test", "single"), ("hard", "single")]:
            with np.load(os.path.join(out_pred, "%s.npz" % name)) as z:
                preds[name] = {"accs": list(z["accs"]), "kind": kind,
                               "out": {k: z[k] for k in z.files if k != "accs"}}
        metrics = summarise(preds, labels_from_table, hpa_table)
        tmp = out_metrics + ".new"
        write_outputs({}, metrics, old["settings"], old["model"], os.path.join(res, "_unused"),
                      tmp, old["started"])
        doc = json.load(open(tmp, encoding="utf-8"))
        doc["metrics_recomputed"] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     "why": "per-location MCC overflowed in 32-bit integers; "
                                            "recomputed from the stored predictions"}
        with open(out_metrics, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
        os.remove(tmp)
        shutil.rmtree(os.path.join(res, "_unused"), ignore_errors=True)
        print("metrics recomputed from the stored predictions: %s" % out_metrics)
        return 0

    if args.dry_run:
        preds, sel2 = collect({"val": ("val", "single")}, base2, args.model, res, base1)
        y = labels_from_table(preds["val"]["accs"])
        worst = 0.0
        for v in V2_VARIANTS:
            s = sel2[v]
            for seed in SEEDS:
                rec = json.load(open(os.path.join(res, "training", TR.tag(
                    args.model, v, s["lr"], s["dropout"], seed) + ".json"), encoding="utf-8"))
                q = float((preds["val"]["out"]["v2_%s_s%d" % (v, seed)].argmax(1) == y).mean())
                worst = max(worst, abs(q - rec["val_q10"]))
                print("%-4s seed %d  val Q10 %.4f  recorded %.4f" % (v, seed, q, rec["val_q10"]))
        print("largest difference from the training records: %.6f" % worst)
        if worst > 1.0 / len(y):
            raise SystemExit("rehearsal does not reproduce the training records")
        # every output step, with validation proteins standing in for HPA (label sets of one)
        val_tab = pd.DataFrame({"acc": preds["val"]["accs"], "clean": True})
        for k, c in enumerate(common.CLASSES):
            val_tab["y_" + c] = (y == k).astype(int)
        fake_hpa = dict(preds["val"], kind="hpa")
        fake_hpa["out"] = dict(fake_hpa["out"])
        for p in V1_POOLINGS:   # version 1 heads are not scored on validation here
            for key in ["v1_%s_s%d" % (p, s) for s in SEEDS] + ["v1_%s_ens" % p]:
                fake_hpa["out"][key] = fake_hpa["out"][
                    "v2_c_ens" if key.endswith("_ens") else "v2_c_s1337"]
        stand_in = {"hpa": fake_hpa, "test": preds["val"], "hard": preds["val"]}
        metrics = summarise(stand_in, labels_from_table, val_tab)
        scratch = os.path.join(common.ROOT, "data", "evaluation_rehearsal_v2")
        shutil.rmtree(scratch, ignore_errors=True)
        write_outputs(stand_in, metrics, sel2, args.model, scratch,
                      os.path.join(scratch, "metrics.json"), "rehearsal")
        m = json.load(open(os.path.join(scratch, "metrics.json"), encoding="utf-8"))
        print("output steps ok: jobs %s, main claim %s" % (sorted(m["jobs"]),
                                                          m["main_claim"]["verdict"]))
        shutil.rmtree(scratch)
        print("rehearsal ok; scratch removed, nothing kept")
        return 0

    if os.path.exists(out_metrics) or os.path.exists(out_pred):
        raise SystemExit("%s or its predictions/ exist: the version 2 test sets have been "
                         "evaluated already; nothing is run again" % out_metrics)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    jobs = {"hpa": ("hpa", "hpa"), "test": ("test", "single"), "hard": ("hard", "single")}
    preds, sel2 = collect(jobs, base2, args.model, res, base1)
    metrics = summarise(preds, labels_from_table, hpa_table)
    write_outputs(preds, metrics, sel2, args.model, out_pred, out_metrics, started)
    print("written: %s and %s" % (out_pred, out_metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
