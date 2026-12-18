"""P5 data preparation: run once after downloading BreakHis and PCam.

Usage (from the 05_P5_data folder):
    python p5_prepare.py --data ../data
    python p5_prepare.py --data ../data --only breakhis
Outputs go to ./outputs. Nothing in the data folder is modified, except that PCam .h5.gz
files are decompressed next to themselves when no .h5 exists yet (needs about 9 GB free).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd

import breakhis as bh
import pcam

SEED = 2026


def find_breakhis(data: Path) -> Path | None:
    for cand in [data / "BreaKHis_v1", data / "breakhis", data]:
        if cand.exists() and next(cand.rglob("SOB_*.png"), None) is not None:
            return cand
    return None


def find_pcam(data: Path) -> Path | None:
    for cand in [data / "pcam", data / "PCam", data]:
        if cand.exists() and (any(cand.glob("camelyonpatch_level_2_split_*")) ):
            return cand
    return None


def run_breakhis(root: Path, out: Path, log: dict) -> None:
    t = time.time()
    man, unparsed = bh.scan(root)
    man.to_csv(out / "breakhis_manifest.csv", index=False)
    checks = pd.DataFrame(bh.validate(man, unparsed))
    checks.to_csv(out / "breakhis_checks.csv", index=False)
    if unparsed:
        (out / "breakhis_unparsed.txt").write_text("\n".join(unparsed))
    folds = bh.patient_folds(man, seed=SEED)
    folds.to_csv(out / "breakhis_folds.csv", index=False)
    bh.fold_summary(man, folds).to_csv(out / "breakhis_fold_summary.csv", index=False)
    stain, samples = bh.stain_per_patient(root, man, seed=SEED)
    stain.to_csv(out / "breakhis_stain_per_patient.csv", index=False)
    bh.stain_per_fold(folds, samples).to_csv(out / "breakhis_stain_per_fold.csv", index=False)
    log["breakhis"] = dict(root=str(root), images=len(man), patients=int(man.patient_id.nunique()),
                           checks_pass=int((checks.status == "PASS").sum()), checks_total=len(checks),
                           seconds=round(time.time() - t, 1))


def run_pcam(root: Path, out: Path, log: dict, n_train: int, n_valid: int, n_test: int) -> None:
    t = time.time()
    ver = pcam.verify(root)
    ver.to_csv(out / "pcam_checksums.csv", index=False)
    need = sum((root / n).stat().st_size for n in pcam.MD5 if n.endswith(".gz") and (root / n).exists()
               and not (root / n[:-3]).exists()) * 1.3
    if need and shutil.disk_usage(root).free < need:
        raise SystemExit(f"Not enough free space to decompress PCam (need about {need / 1e9:.1f} GB)")
    log["pcam_decompressed"] = pcam.decompress(root)
    checks = pd.DataFrame([pcam.check_split(root, s) for s in pcam.SPLITS])
    checks.to_csv(out / "pcam_checks.csv", index=False)
    overlap = pcam.slide_overlap(root)
    sub = pd.concat([pcam.subset(root, "train", n_train, SEED), pcam.subset(root, "valid", n_valid, SEED),
                     pcam.subset(root, "test", n_test, SEED)], ignore_index=True)
    sub.to_csv(out / "pcam_subset.csv", index=False)
    pcam.stain_per_slide(root, sub, seed=SEED).to_csv(out / "pcam_stain_per_slide.csv", index=False)
    log["pcam"] = dict(root=str(root), checksums_ok=int(ver.md5_ok.fillna(False).sum()), slide_overlap=overlap,
                       subset_sizes=sub.split.value_counts().to_dict(), seconds=round(time.time() - t, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder holding BreaKHis_v1/ and pcam/")
    ap.add_argument("--out", default=Path(__file__).with_name("outputs"), type=Path)
    ap.add_argument("--only", choices=["breakhis", "pcam"])
    ap.add_argument("--pcam-train", type=int, default=20000)
    ap.add_argument("--pcam-valid", type=int, default=4000)
    ap.add_argument("--pcam-test", type=int, default=8000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logf = a.out / "p5_log.json"
    log = json.loads(logf.read_text()) if logf.exists() else {}   # keep the other dataset's entry
    log.update(seed=SEED, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if a.only in (None, "breakhis"):
        r = find_breakhis(a.data)
        if r is None:
            print("BreakHis not found: extract BreaKHis_v1.tar.gz into", a.data)
        else:
            run_breakhis(r, a.out, log)
    if a.only in (None, "pcam"):
        r = find_pcam(a.data)
        if r is None:
            print("PCam not found: put the camelyonpatch_level_2_split_* files in", a.data / "pcam")
        else:
            run_pcam(r, a.out, log, a.pcam_train, a.pcam_valid, a.pcam_test)
    logf.write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
