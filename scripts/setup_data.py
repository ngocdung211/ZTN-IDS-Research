"""
One-command data setup script for reproducing this project on any computer.

What this script downloads (automatically skipped if already present):
  1. Reference ZTN repository (`Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework`,
     pinned to commit `570a3b5`) -> `./reference_repo/`
     Contains:
       - `reference_repo/Data/cicids2017_0.01km.csv` (2.5 MB, 19 features)
       - `reference_repo/Data/oracle_rf_100_0.01.csv` (14 MB, 200 features)
  2. HuggingFace `lacg030175/CICIDS2017` (`temporal` split, CC-BY-4.0)
     -> `./data/hf_cicids2017_temporal/train.parquet` (253 MB)
     -> `./data/hf_cicids2017_temporal/test.parquet`  (69 MB)

Usage:
    python scripts/setup_data.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_REPO_URL = "https://github.com/Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework.git"
REF_COMMIT = "570a3b5"
REF_DIR = ROOT / "reference_repo"

HF_DIR = ROOT / "data" / "hf_cicids2017_temporal"
HF_FILES = {
    "train.parquet": "https://huggingface.co/datasets/lacg030175/CICIDS2017/resolve/main/temporal/train-00000-of-00001.parquet",
    "test.parquet": "https://huggingface.co/datasets/lacg030175/CICIDS2017/resolve/main/temporal/test-00000-of-00001.parquet",
}


def setup_reference_repo() -> None:
    cicids_csv = REF_DIR / "Data" / "cicids2017_0.01km.csv"
    oracle_csv = REF_DIR / "Data" / "oracle_rf_100_0.01.csv"
    if cicids_csv.exists() and oracle_csv.exists():
        print(f"[OK] Reference datasets already present in {REF_DIR / 'Data'}")
        return

    if REF_DIR.exists():
        print(f"[INFO] Removing incomplete directory {REF_DIR} ...")
        shutil.rmtree(REF_DIR)

    print(f"[1/2] Cloning reference repository into {REF_DIR} ...")
    subprocess.run(["git", "clone", REF_REPO_URL, str(REF_DIR)], check=True)
    subprocess.run(["git", "-C", str(REF_DIR), "checkout", REF_COMMIT], check=True)
    print(f"[OK] Checked out reference repo at commit {REF_COMMIT}.")


def _download_with_progress(url: str, dest: Path) -> None:
    tmp_dest = dest.with_suffix(".parquet.part")

    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = 100.0 * downloaded / total_size
        mb_done = downloaded / (1024 * 1024)
        mb_tot = total_size / (1024 * 1024)
        sys.stdout.write(f"\r    {dest.name}: {mb_done:6.1f} / {mb_tot:6.1f} MB ({pct:5.1f}%)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp_dest, reporthook=_hook)
    sys.stdout.write("\n")
    tmp_dest.replace(dest)


def setup_hf_cicids2017() -> None:
    HF_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[2/2] Checking HuggingFace lacg030175/CICIDS2017 (temporal) in {HF_DIR} ...")
    for fname, url in HF_FILES.items():
        dest = HF_DIR / fname
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"[OK] {dest.name} already exists ({dest.stat().st_size / (1024*1024):.1f} MB).")
            continue
        print(f"    Downloading {fname} ...")
        _download_with_progress(url, dest)
        print(f"[OK] Saved {dest} ({dest.stat().st_size / (1024*1024):.1f} MB).")


if __name__ == "__main__":
    setup_reference_repo()
    setup_hf_cicids2017()
    print("\nAll datasets are ready! You can now run CP1, CP2, or CP3 experiments.")
