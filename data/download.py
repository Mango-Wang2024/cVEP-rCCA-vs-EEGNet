"""Download the Thielen 2021 offline cVEP data and verify SHA256 checksums.

Source: https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3/  (CC0)
Usage:  python data/download.py [--out data/raw] [--workers 8]
Only the files listed in data/checksums.sha256 are fetched (about 1.5 GB):
the 150 GDF recordings (30 subjects x 5 blocks), their labels, and the codes.
"""
import argparse
import hashlib
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3/"
HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(item, out: Path, retries: int = 4) -> str:
    digest, rel = item
    dest = out / rel
    if dest.exists() and sha256(dest) == digest:
        return "ok"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + urllib.parse.quote(rel)
    for _ in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            if sha256(tmp) == digest:
                tmp.rename(dest)
                return "downloaded"
        except Exception as exc:  # network error: retry
            last = exc
    return f"FAILED {rel}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "raw"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    items = [line.split(" ", 1) for line in (HERE / "checksums.sha256").read_text().splitlines() if line]
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda it: fetch(it, out), items))
    failed = [r for r in res if r.startswith("FAILED")]
    print(f"{len(res) - len(failed)}/{len(res)} files present and verified in {out}")
    for r in failed:
        print(r)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
