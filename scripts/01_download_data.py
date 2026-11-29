"""Fetch the raw datasets and check them against docs/data-manifest.json.

    python scripts/01_download_data.py            download and verify against the manifest
    python scripts/01_download_data.py --record   first download: write the manifest

Sources (none is redistributed in this repository):
  * DeepLoc 1.0 dataset, DTU Health Tech: the 13,858 proteins with their location label and
    the official test-set flag.
  * Stärk et al. 2021 (light attention) repository, pinned commit: the same proteins split
    into training / validation / test FASTA files, plus setHARD, a second test set.
  * DeepLoc 2.0 sorting-signal set, DTU Health Tech: experimentally annotated signal
    positions, used only for the biology checks.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "docs", "data-manifest.json")

LA_COMMIT = "7b0be1e64a91db8ad1a8feae994a4d09aa9d7b1b"
LA_BASE = ("https://raw.githubusercontent.com/HannesStark/protein-localization/%s/data_files/"
           % LA_COMMIT)
DTU = "https://services.healthtech.dtu.dk/services/"

SOURCES = [
    ("deeploc1/deeploc_data.fasta", DTU + "DeepLoc-1.0/deeploc_data.fasta",
     "DeepLoc 1.0 dataset with the official test flag"),
    ("light_attention/deeploc_complete_dataset.fasta", LA_BASE + "deeploc_complete_dataset.fasta",
     "light-attention copy of the DeepLoc dataset, to compare with the DTU file"),
    ("light_attention/deeploc_our_train_set.fasta", LA_BASE + "deeploc_our_train_set.fasta",
     "training part of the published homology-aware train/validation split"),
    ("light_attention/deeploc_our_val_set.fasta", LA_BASE + "deeploc_our_val_set.fasta",
     "validation part of the same split"),
    ("light_attention/deeploc_test_set.fasta", LA_BASE + "deeploc_test_set.fasta",
     "the DeepLoc test set as used by light attention"),
    ("light_attention/setHARD.fasta", LA_BASE + "setHARD.fasta",
     "setHARD, a second test set with <=20% identity to everything else"),
    ("deeploc2/SortingSignalsSwissprot.csv", DTU + "DeepLoc-2.0/data/SortingSignalsSwissprot.csv",
     "experimentally annotated sorting-signal positions (biology checks only)"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest):
    tmp = dest + ".part"
    # identity: GitHub's raw host otherwise sends gzip, and Content-Length is then the
    # compressed size, which cannot be checked against the bytes written.
    with requests.get(url, stream=True, timeout=60,
                      headers={"User-Agent": "research-download-script",
                               "Accept-Encoding": "identity"}) as r:
        r.raise_for_status()
        expected = r.headers.get("Content-Length")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
    size = os.path.getsize(tmp)
    if expected is not None and int(expected) != size:
        os.remove(tmp)
        raise SystemExit("size mismatch for %s: header %s, got %d" % (url, expected, size))
    os.replace(tmp, dest)
    return size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true",
                    help="write docs/data-manifest.json from this download")
    args = ap.parse_args()

    manifest = {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as fh:
            manifest = {e["path"]: e for e in json.load(fh)["files"]}
    elif not args.record:
        raise SystemExit("no manifest at %s; run once with --record" % MANIFEST)

    entries = []
    for rel, url, why in SOURCES:
        dest = os.path.join(ROOT, "data", "raw", rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        t0 = time.time()
        size = fetch(url, dest)
        digest = sha256(dest)
        print("%-52s %10d bytes  %.1f s" % (rel, size, time.time() - t0), flush=True)
        if not args.record:
            known = manifest.get(rel)
            if known is None or known["bytes"] != size or known["sha256"] != digest:
                raise SystemExit("%s does not match the manifest" % rel)
        entries.append({"path": rel, "url": url, "bytes": size, "sha256": digest, "why": why})

    if args.record:
        with open(MANIFEST, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"retrieved": time.strftime("%Y-%m-%d"), "files": entries}, fh, indent=2)
            fh.write("\n")
        print("manifest written: %s" % MANIFEST)
    else:
        print("all %d files match the manifest" % len(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
