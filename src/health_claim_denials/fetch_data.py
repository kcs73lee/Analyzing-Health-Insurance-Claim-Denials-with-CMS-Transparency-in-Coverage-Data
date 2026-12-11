## Data retrieval: downloads the CMS Transparency in Coverage releases over HTTPS, checks them, unpacks the Excel
## workbook of each release into data/real_tic/<year>/ and records where every file came from in manifest.json.
## CMS publishes no query API for these files, only one stable URL per release, so this fetches those URLs.
import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from health_claim_denials.real_tic import RAW

BASE = "https://download.cms.gov/marketplace-puf"
YEARS = [2022, 2023, 2024, 2025, 2026]
HEADERS = {"User-Agent": "research-data-fetch/1.0"}   ## generic client name, no personal details


## The address of one release's zip file.
def url_for(year: int, base: str = BASE) -> str:
    return f"{base}/{year}/transparency-in-coverage-puf.zip"


## Ask the server about a file without downloading it: size in bytes and last-modified date. Returns None if unreachable.
def remote_info(url: str, timeout: int = 30):
    try:
        with urlopen(Request(url, headers=HEADERS, method="HEAD"), timeout=timeout) as r:
            return {"bytes": int(r.headers.get("Content-Length", -1)), "last_modified": r.headers.get("Last-Modified", "")}
    except (URLError, TimeoutError, OSError):
        return None


## Fingerprint of a file; if the fingerprint is unchanged the content is unchanged.
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


## Download one URL to dest. Writes to a ".part" file first and renames only after the size checks out,
## so a dropped connection never leaves a half file that looks complete. Retries with a growing wait.
def download(url: str, dest: Path, tries: int = 3, timeout: int = 60) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=timeout) as r, open(part, "wb") as f:
                expected = int(r.headers.get("Content-Length", -1))
                shutil.copyfileobj(r, f)
            got = part.stat().st_size
            if got == 0 or (expected >= 0 and got != expected):
                raise OSError(f"incomplete download: got {got} bytes, expected {expected}")
            os.replace(part, dest)
            return got
        except (URLError, TimeoutError, OSError):
            part.unlink(missing_ok=True)
            if attempt == tries:
                raise
            time.sleep(2 ** attempt)


## Check the zip is intact and holds exactly one Excel workbook, then unpack only that file.
## Only the bare file name is used, so a hostile path inside the zip cannot write outside out_dir.
def extract_workbook(zip_path: Path, out_dir: Path) -> str:
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"corrupt member in {zip_path.name}: {bad}")
        books = [n for n in z.namelist() if n.lower().endswith(".xlsx") and not n.endswith("/")]
        if len(books) != 1:
            raise ValueError(f"expected one .xlsx in {zip_path.name}, found {books}")
        name = Path(books[0]).name
        with z.open(books[0]) as src, open(out_dir / name, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return name


## Fetch one release. A copy already on disk is kept (status "cached", or "cached, remote changed" if the server's
## size differs) unless force is set; a missing copy is downloaded, verified and unpacked.
def fetch_release(year: int, raw: Path = RAW, base: str = BASE, force: bool = False) -> dict:
    url, folder = url_for(year, base), raw / str(year)
    zip_path, info = folder / "puf.zip", remote_info(url_for(year, base))
    if zip_path.exists() and not force:
        status = "cached" if info is None or info["bytes"] in (-1, zip_path.stat().st_size) else "cached, remote changed"
    else:
        download(url, zip_path)
        status = "downloaded"
    workbook = extract_workbook(zip_path, folder)
    return {"year": year, "url": url, "status": status, "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path),
            "last_modified": (info or {}).get("last_modified", ""), "workbook": workbook}


## Fetch every release, write manifest.json (the record of where the raw data came from) and return its rows.
def fetch_all(years=YEARS, raw: Path = RAW, base: str = BASE, force: bool = False) -> list:
    rows = [fetch_release(y, raw, base, force) for y in years]
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {"source": base, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "releases": rows}
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows


## Command line: python -m health_claim_denials.fetch_data [--force] [--years 2024 2025]
def main():
    ap = argparse.ArgumentParser(description="Download the CMS Transparency in Coverage releases.")
    ap.add_argument("--force", action="store_true", help="download again even if a copy exists")
    ap.add_argument("--years", type=int, nargs="+", default=YEARS)
    a = ap.parse_args()
    for r in fetch_all(a.years, force=a.force):
        print(f"{r['year']}: {r['status']:<24} {r['bytes']:>10,} bytes  sha256 {r['sha256'][:12]}  {r['workbook']}")


if __name__ == "__main__":
    main()
