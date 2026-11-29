"""Fetch current UniProt annotation for the test proteins and the 146 dual-label proteins.

    python scripts/11_fetch_uniprot.py

Used only by the exploratory biology checks: keywords, protein families and the current
subcellular-location comment. Accessions are sent in batches of 100 to the UniProt REST API;
an accession that has since been merged into another entry is looked up as a secondary
accession. The labels of the analysis are never changed from this file.

Writes data/raw/uniprot/annotations.tsv (not redistributed) and results/uniprot_fetch.json
(release, date, bytes, what could not be found).
"""

import csv
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

BASE = "https://rest.uniprot.org/uniprotkb/"
FIELDS = "accession,protein_name,organism_name,keyword,protein_families,cc_subcellular_location"
HEADERS = {"User-Agent": "research-download-script"}


def get(url, params):
    for attempt in range(4):
        r = requests.get(url, params=params, headers=HEADERS, timeout=120)
        if r.status_code == 200:
            return r
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()


def main():
    df = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    wanted = list(df.loc[df["set"].isin(["test", "cn"]), "acc"])
    rows, total_bytes, release = [], 0, None
    for i in range(0, len(wanted), 100):
        batch = wanted[i:i + 100]
        r = get(BASE + "accessions", {"accessions": ",".join(batch), "fields": FIELDS,
                                      "format": "tsv"})
        total_bytes += len(r.content)
        release = (r.headers.get("X-UniProt-Release"), r.headers.get("X-UniProt-Release-Date"))
        for rec in csv.DictReader(io.StringIO(r.text), delimiter="\t"):
            rec["requested"] = rec["Entry"]
            rows.append(rec)
        time.sleep(0.3)
    found = {r["requested"] for r in rows}
    merged, missing = {}, []
    for acc in [a for a in wanted if a not in found]:
        r = get(BASE + "search", {"query": "sec_acc:%s" % acc, "fields": FIELDS,
                                  "format": "tsv"})
        total_bytes += len(r.content)
        recs = list(csv.DictReader(io.StringIO(r.text), delimiter="\t"))
        if len(recs) == 1:
            recs[0]["requested"] = acc
            rows.append(recs[0])
            merged[acc] = recs[0]["Entry"]
        else:
            missing.append(acc)
        time.sleep(0.3)

    out_dir = os.path.join(common.RAW, "uniprot")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "annotations.tsv"), sep="\t", index=False)
    report = {"retrieved": time.strftime("%Y-%m-%d"), "uniprot_release": release[0],
              "release_date": release[1], "requested": len(wanted), "found": len(rows),
              "found_via_secondary_accession": merged, "not_found": missing,
              "bytes_downloaded": total_bytes}
    with open(os.path.join(common.ROOT, "results", "uniprot_fetch.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) else len(v))
                      for k, v in report.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
