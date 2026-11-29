"""The single evaluation of the analysis plan (K12): every pre-registered model, every test set.

    python scripts/09_evaluate.py --dry-run   rehearsal on the validation set; writes nothing
    python scripts/09_evaluate.py             the one evaluation; refuses to run a second time

Models: the baseline (logistic regression, linear SVM), the chosen setting of each pooling
(a, b, c) with seeds 1337-1339, and the three-seed ensemble of each pooling (mean of the
probabilities). Data: setDeepLoc (test), setHARD (hard), the 146 Cytoplasm-Nucleus proteins
(cn), and the three deletion variants of the test set.

Writes results/predictions/<job>.npz (probabilities per model), the attention weights of the
attention-pooling heads on the test set, and results/final_metrics.json: Q10, Gorodkin R_K,
macro-F1, per-class F1 / sensitivity / MCC and confusion matrices; seed means and sds; the
paired bootstrap comparisons of K9; the pass marks of K10; and the DeepLoc reference row.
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
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef  # noqa: E402

import common  # noqa: E402
import features as F  # noqa: E402
import reference as R  # noqa: E402

SEEDS = [1337, 1338, 1339]
POOLINGS = ["a", "b", "c"]
PRIMARY = "b"
TEST_JOBS = ["test", "hard", "cn", "test_N30", "test_M30", "test_C30"]
BOOT_N, BOOT_SEED = 2000, 20261129
OUT_PRED = os.path.join(common.ROOT, "results", "predictions")
OUT_METRICS = os.path.join(common.ROOT, "results", "final_metrics.json")


def load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train", os.path.join(common.ROOT, "scripts", "08_train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def baseline_outputs(feats, job, kind):
    m = np.load(os.path.join(common.ROOT, "results", "models", "baseline_%s.npz" % kind))
    key = job.replace("_", ":", 1) if job.startswith("test_") else job  # test_N30 -> test:N30
    part = feats[feats["job"] == key]
    if part.empty:
        raise SystemExit("no baseline features for %s" % job)
    z = (part[F.NAMES].values - m["mean"]) / m["sd"]
    scores = z @ m["coef"].T + m["intercept"]
    return list(part["acc"]), scores


def head_outputs(T, pooling, job, setting, seed, want_attention):
    data = T.Residues(job) if pooling == "c" else T.Pooled(job, pooling)
    model = (T.AttentionHead if pooling == "c" else T.Head)(data.d, setting["dropout"])
    name = T.tag(pooling, setting["lr"], setting["dropout"], seed)
    model.load_state_dict(torch.load(os.path.join(common.ROOT, "results", "models",
                                                  "head_%s.pt" % name), weights_only=True))
    model.eval()
    probs = np.zeros((data.n, len(common.CLASSES)), np.float32)
    att = [None] * data.n if want_attention else None
    lengths = getattr(data, "lengths", None)
    order = torch.argsort(lengths) if lengths is not None else torch.arange(data.n)
    with torch.inference_mode():
        for start in range(0, data.n, data.eval_batch):
            idx = order[start:start + data.eval_batch]
            inputs, _ = data.batch(idx)
            probs[idx.numpy()] = torch.softmax(model(*inputs), 1).numpy()
            if want_attention:
                a = model.weights(*inputs)
                for k, i in enumerate(idx.tolist()):
                    att[i] = a[k, :int(lengths[i])].numpy().astype(np.float16)
    return probs, att, data


def accessions_of(data, pooling, job):
    if pooling == "c":
        accs = []
        d = os.path.join(common.ROOT, "data", "embeddings", "esm2_t12_35M_UR50D", job)
        i = 0
        while os.path.exists(os.path.join(d, "shard_%05d_meta.npz" % i)):
            accs += list(np.load(os.path.join(d, "shard_%05d_meta.npz" % i))["accs"])
            i += 1
        return accs
    p = np.load(os.path.join(common.ROOT, "data", "embeddings", "esm2_t12_35M_UR50D",
                             "pooled_%s.npz" % job))
    return list(p["accs"])


def class_metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=range(len(common.CLASSES)))
    out = {"q10": float((y == pred).mean()), "gorodkin": float(matthews_corrcoef(y, pred)),
           "macro_f1": float(f1_score(y, pred, average="macro",
                                      labels=range(len(common.CLASSES)), zero_division=0)),
           "per_class": {}, "confusion": cm.tolist()}
    for k, c in enumerate(common.CLASSES):
        tp = cm[k, k]
        fn = cm[k].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = cm.sum() - tp - fn - fp
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        out["per_class"][c] = {
            "n": int(cm[k].sum()),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else None,
            "mcc": float((tp * tn - fp * fn) / den) if den else None}
    return out


def deeploc_reference():
    m = np.array(R.DEEPLOC_TABLE5)
    y = np.repeat(np.arange(10), m.sum(1))
    pred = np.concatenate([np.repeat(np.arange(10), row) for row in m])
    out = class_metrics(y, pred)
    out["published"] = R.DEEPLOC_TEST
    return out


def paired_bootstrap(correct_a, correct_b, rng):
    """Difference in Q10 (b minus a) with a percentile 95% interval over resampled proteins."""
    n = len(correct_a)
    diffs = np.empty(BOOT_N)
    for i in range(BOOT_N):
        idx = rng.integers(0, n, n)
        diffs[i] = correct_b[idx].mean() - correct_a[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float(correct_b.mean() - correct_a.mean()),
            "ci95": [float(lo), float(hi)], "differs": bool(lo > 0 or hi < 0)}


def run(jobs, attention_job):
    T = load_train_module()
    df = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet")).set_index("acc")
    feats = pd.read_parquet(os.path.join(common.PROCESSED, "baseline_features.parquet"))
    settings = {p: json.load(open(os.path.join(common.ROOT, "results", "training",
                                               "selection_%s.json" % p),
                                  encoding="utf-8"))["chosen"] for p in POOLINGS}
    preds = {}
    for job in jobs:
        t0 = time.time()
        out = {}
        accs_ref = None
        for kind in ("logreg", "linear_svm"):
            accs, scores = baseline_outputs(feats, job, kind)
            accs_ref = accs if accs_ref is None else accs_ref
            if accs != accs_ref:
                raise SystemExit("baseline order differs in %s" % job)
            out[kind] = softmax(scores) if kind == "logreg" else scores
        attention = {}
        for p in POOLINGS:
            for seed in SEEDS:
                want_att = (p == "c" and job == attention_job)
                probs, att, data = head_outputs(T, p, job, settings[p], seed, want_att)
                if accessions_of(data, p, job) != accs_ref:
                    raise SystemExit("pooling %s order differs in %s" % (p, job))
                out["%s_s%d" % (p, seed)] = probs
                if want_att:
                    attention[seed] = att
            out["%s_ens" % p] = np.mean([out["%s_s%d" % (p, s)] for s in SEEDS], axis=0)
        labels = df.loc[accs_ref, "label_idx"].values
        preds[job] = {"accs": accs_ref, "labels": labels, "out": out, "attention": attention}
        print("%-9s %5d proteins, %d model outputs, %.0f s"
              % (job, len(accs_ref), len(out), time.time() - t0), flush=True)
    return preds, settings


def dry_run():
    """Validation rehearsal: reproduce the training records, then exercise every output step
    on validation predictions standing in for each test job, in a scratch folder."""
    preds, settings = run(["val"], attention_job="val")
    p = preds["val"]
    y = p["labels"]
    sel = json.load(open(os.path.join(common.ROOT, "results", "baseline_selection.json"),
                         encoding="utf-8"))["chosen"]
    worst = 0.0
    for kind in ("logreg", "linear_svm"):
        q = float((p["out"][kind].argmax(1) == y).mean())
        worst = max(worst, abs(q - sel[kind]["val_q10"]))
        print("%-12s val Q10 %.4f  recorded %.4f" % (kind, q, sel[kind]["val_q10"]))
    for pool in POOLINGS:
        for seed in SEEDS:
            s = settings[pool]
            name = "%s_lr%g_do%g_seed%d" % (pool, s["lr"], s["dropout"], seed)
            rec = json.load(open(os.path.join(common.ROOT, "results", "training", name + ".json"),
                                 encoding="utf-8"))
            q = float((p["out"]["%s_s%d" % (pool, seed)].argmax(1) == y).mean())
            worst = max(worst, abs(q - rec["val_q10"]))
            print("%-12s val Q10 %.4f  recorded %.4f" % (name, q, rec["val_q10"]))
    print("largest difference from the training records: %.6f" % worst)
    if worst > 1.0 / len(y):
        raise SystemExit("rehearsal does not reproduce the training records")

    import shutil
    scratch = os.path.join(common.ROOT, "data", "evaluation_rehearsal")
    shutil.rmtree(scratch, ignore_errors=True)
    stand_in = {job: dict(p, attention=p["attention"] if job == "test" else {})
                for job in TEST_JOBS}
    write_outputs(stand_in, settings, scratch, os.path.join(scratch, "metrics.json"), "rehearsal")
    m = json.load(open(os.path.join(scratch, "metrics.json"), encoding="utf-8"))
    q = m["jobs"]["test"]["seed_summary"][PRIMARY]["q10"]["seeds"]
    with np.load(os.path.join(scratch, "attention_c_test.npz")) as a:  # closed before rmtree
        off = a["offsets"]
        w = a["seed1337"]
    sums = [float(w[off[k]:off[k + 1]].astype(np.float32).sum()) for k in range(5)]
    print("output steps ok: %d jobs, pass marks %s, bootstrap %s, attention sums %s, (b) seeds %s"
          % (len(m["jobs"]), sorted(m["pass_marks"]), sorted(m["jobs"]["test"]["bootstrap"]),
             ["%.3f" % s for s in sums], ["%.4f" % x for x in q]))
    shutil.rmtree(scratch)
    print("rehearsal ok; scratch removed, nothing kept")


def write_outputs(preds, settings, pred_dir, metrics_path, started):
    os.makedirs(pred_dir, exist_ok=True)
    for job, p in preds.items():
        np.savez(os.path.join(pred_dir, "%s.npz" % job), accs=np.array(p["accs"]),
                 labels=p["labels"], **{k: v.astype(np.float32) for k, v in p["out"].items()})
    att = preds["test"]["attention"]
    lengths = np.array([len(a) for a in att[SEEDS[0]]])
    np.savez(os.path.join(pred_dir, "attention_c_test.npz"), accs=np.array(preds["test"]["accs"]),
             offsets=np.concatenate([[0], np.cumsum(lengths)]),
             **{"seed%d" % s: np.concatenate(att[s]) for s in SEEDS})

    metrics = {"started": started, "settings": settings, "primary": PRIMARY, "jobs": {}}
    rng = np.random.default_rng(BOOT_SEED)
    for job, p in preds.items():
        y = p["labels"]
        if job == "cn":
            nuc, cyt = common.CLASS_INDEX["Nucleus"], common.CLASS_INDEX["Cytoplasm"]
            metrics["jobs"][job] = {m: {
                "mean_prob_nucleus": float(v[:, nuc].mean()) if m != "linear_svm" else None,
                "mean_prob_cytoplasm": float(v[:, cyt].mean()) if m != "linear_svm" else None,
                "predicted": {common.CLASSES[k]: int(n) for k, n in
                              zip(*np.unique(v.argmax(1), return_counts=True))}}
                for m, v in p["out"].items()}
            continue
        jm = {"models": {m: class_metrics(y, v.argmax(1)) for m, v in p["out"].items()}}
        jm["seed_summary"] = {}
        for pool in POOLINGS:
            vals = {k: [jm["models"]["%s_s%d" % (pool, s)][k] for s in SEEDS]
                    for k in ("q10", "gorodkin", "macro_f1")}
            jm["seed_summary"][pool] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                                            "seeds": v} for k, v in vals.items()}
        if job in ("test", "hard"):
            corr = {pool: np.mean([(p["out"]["%s_s%d" % (pool, s)].argmax(1) == y)
                                   for s in SEEDS], axis=0) for pool in POOLINGS}
            corr["baseline"] = (p["out"]["logreg"].argmax(1) == y).astype(float)
            jm["bootstrap"] = {
                "b_minus_baseline": paired_bootstrap(corr["baseline"], corr["b"], rng),
                "b_minus_a": paired_bootstrap(corr["a"], corr["b"], rng),
                "c_minus_b": paired_bootstrap(corr["b"], corr["c"], rng)}
        metrics["jobs"][job] = jm
    test_b = metrics["jobs"]["test"]["seed_summary"][PRIMARY]["q10"]["mean"]
    hard_a = metrics["jobs"]["hard"]["seed_summary"]["a"]["q10"]["mean"]
    metrics["pass_marks"] = {
        "G1_primary_test_q10": {"value": test_b, "threshold": R.PASS_G1_MIN_Q10,
                                "passed": bool(test_b >= R.PASS_G1_MIN_Q10)},
        "G2_a_hard_q10": {"value": hard_a, "range": list(R.PASS_G2_RANGE),
                          "passed": bool(R.PASS_G2_RANGE[0] <= hard_a <= R.PASS_G2_RANGE[1])}}
    metrics["reference"] = {"deeploc_test": deeploc_reference(),
                            "light_attention_prott5": R.LIGHT_ATTENTION_PROTT5,
                            "schmirler_esm2_35m_mean_sethard": R.SCHMIRLER_ESM2_35M_MEAN_SETHARD}
    metrics["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(metrics_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(metrics, fh, indent=1)
        fh.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    if args.dry_run:
        dry_run()
        return 0
    if os.path.exists(OUT_METRICS) or os.path.exists(OUT_PRED):
        raise SystemExit("results/final_metrics.json or results/predictions/ exists: the test "
                         "sets have been evaluated already (K12); nothing is run again")
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    preds, settings = run(TEST_JOBS, attention_job="test")
    write_outputs(preds, settings, OUT_PRED, OUT_METRICS, started)
    print("written: %s and %s" % (OUT_PRED, OUT_METRICS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
