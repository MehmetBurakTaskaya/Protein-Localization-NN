"""Compare a from-scratch rebuild with the published outputs, by content.

    python scripts/compare_rebuild.py <published repo> <rebuilt repo> [skip ...]

Paths containing any of the optional `skip` strings are left out (for example `v2` when only
version 1 was rebuilt).

Figures, tables and CSV: bytes. JSON: values, after dropping fields that record time, speed,
memory or dates. NPZ: every array exactly (the zip container stores timestamps). PT: every
tensor exactly. Every file under results/, figures/ and docs/ that git tracks in the published
repository is checked.
"""

import torch  # first: on this machine pandas/pyarrow before torch breaks torch's DLL load

import json
import os
import subprocess
import sys

import numpy as np

VOLATILE = ("second", "minute", "started", "finished", "retrieved", "gb_per_s", "peak",
            "wall", "invocations", "per_second", "release_date")


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not any(s in k for s in VOLATILE)}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def diff_json(a, b, path=""):
    out = []
    if type(a) is not type(b):
        return ["%s: %r vs %r" % (path, a, b)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append("%s/%s: only in one" % (path, k))
            else:
                out += diff_json(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            return ["%s: length %d vs %d" % (path, len(a), len(b))]
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_json(x, y, "%s[%d]" % (path, i))
    elif a != b:
        out.append("%s: %r vs %r" % (path, a, b))
    return out


def compare(fa, fb):
    if fa.endswith(".json"):
        d = diff_json(strip(json.load(open(fa, encoding="utf-8"))),
                      strip(json.load(open(fb, encoding="utf-8"))))
        return ("same values" if not d else "DIFFERS"), d[:5]
    if fa.endswith(".npz"):
        with np.load(fa) as a, np.load(fb) as b:
            if sorted(a.files) != sorted(b.files):
                return "DIFFERS", ["array names differ"]
            bad = [k for k in a.files if not np.array_equal(a[k], b[k])]
            return ("same arrays" if not bad else "DIFFERS"), bad[:5]
    if fa.endswith(".pt"):
        a, b = torch.load(fa, weights_only=True), torch.load(fb, weights_only=True)
        bad = [k for k in a if k not in b or not torch.equal(a[k], b[k])]
        return ("same tensors" if not bad and set(a) == set(b) else "DIFFERS"), bad[:5]
    same = open(fa, "rb").read() == open(fb, "rb").read()
    return ("same bytes" if same else "DIFFERS"), []


def main():
    pub, new, skip = sys.argv[1], sys.argv[2], sys.argv[3:]
    files = subprocess.run(["git", "-C", pub, "ls-files", "results", "figures", "docs"],
                           capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in files if not any(s in f for s in skip)]
    counts, bad = {}, []
    for f in files:
        fa, fb = os.path.join(pub, f), os.path.join(new, f)
        if not os.path.exists(fb):
            verdict, detail = "MISSING", []
        else:
            verdict, detail = compare(fa, fb)
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict in ("DIFFERS", "MISSING"):
            bad.append((f, verdict, detail))
    print(json.dumps(counts))
    for f, v, d in bad:
        print("%-8s %s" % (v, f))
        for line in d:
            print("         %s" % line)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
