"""Version 2 downloads: the HPA test set, MMseqs2 and the ESM-2 checkpoints.

    python scripts/v2/01_download.py [--record] [--models esm2_t33_650M_UR50D ...]

The HPA file and the MMseqs2 archive are checked against docs/v2-data-manifest.json (written with
--record on the first download). Checkpoints are fetched from the Hugging Face Hub at the revisions
pinned in v2common.MODELS, safetensors only.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import v2common as V  # noqa: E402

MANIFEST = os.path.join(V.ROOT, "docs", "v2-data-manifest.json")
SOURCES = [
    ("deeploc2_hpa/hpa_testset.csv",
     "https://services.healthtech.dtu.dk/services/DeepLoc-2.0/data/hpa_testset.csv",
     "Human Protein Atlas test set of DeepLoc 2.0: the untouched test set of version 2"),
    ("mmseqs2/mmseqs-win64.zip",
     "https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-win64.zip",
     "MMseqs2 release 20-ae60e, to remove HPA proteins homologous to the training data"),
]
FILES = ["config.json", "model.safetensors", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.txt"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest):
    tmp = dest + ".part"
    with requests.get(url, stream=True, timeout=120, allow_redirects=True,
                      headers={"User-Agent": "research-download-script",
                               "Accept-Encoding": "identity"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
    os.replace(tmp, dest)
    return os.path.getsize(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--models", nargs="*", default=["esm2_t33_650M_UR50D"])
    args = ap.parse_args()

    known = {}
    if os.path.exists(MANIFEST):
        known = {e["path"]: e for e in json.load(open(MANIFEST, encoding="utf-8"))["files"]}
    elif not args.record:
        raise SystemExit("no manifest at %s; run once with --record" % MANIFEST)
    entries = []
    for rel, url, why in SOURCES:
        dest = os.path.join(V.common.RAW, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        size = fetch(url, dest)
        digest = sha256(dest)
        print("%-34s %10d bytes" % (rel, size), flush=True)
        if not args.record and (rel not in known or known[rel]["sha256"] != digest):
            raise SystemExit("%s does not match the manifest" % rel)
        entries.append({"path": rel, "url": url, "bytes": size, "sha256": digest, "why": why})
    if args.record:
        with open(MANIFEST, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"retrieved": time.strftime("%Y-%m-%d"), "files": entries}, fh, indent=2)
            fh.write("\n")

    tool_dir = V.ensure(V.TOOLS)
    with zipfile.ZipFile(os.path.join(V.common.RAW, "mmseqs2", "mmseqs-win64.zip")) as z:
        z.extractall(tool_dir)
    print("MMseqs2 unpacked into %s" % tool_dir, flush=True)

    from huggingface_hub import snapshot_download
    for name in args.models:
        rev = V.MODELS[name][0]
        dest = os.path.join(V.ROOT, "models", name)
        t0 = time.time()
        snapshot_download(repo_id="biohub/" + name, revision=rev, allow_patterns=FILES,
                          local_dir=dest)
        size = sum(os.path.getsize(os.path.join(dest, f)) for f in FILES)
        print("%-22s %s  %.1f MB  %.0f s" % (name, (rev or "latest")[:10], size / 1e6,
                                            time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
