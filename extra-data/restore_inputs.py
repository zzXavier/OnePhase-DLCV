"""Fetch the original public photos and verify the exact bytes used for the crops."""
import csv
import hashlib
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

folder = Path(__file__).resolve().parent / "inputs"
with (folder / "sources.csv").open(encoding="utf-8-sig", newline="") as src:
    for row in csv.DictReader(src):
        url = row["download_url"]
        path = folder / row["filename"]
        if urlsplit(url).scheme != "https" or path.resolve().parent != folder.resolve():
            raise ValueError("Unexpected source or output path")
        if path.exists():
            payload = path.read_bytes()
        else:
            with urlopen(url, timeout=60) as response:
                payload = response.read(16 * 1024 * 1024)
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected bytes for {path.name}. No file was replaced.")
        if not path.exists():
            with path.open("xb") as dest:
                dest.write(payload)
        print(f"Verified {path.name}")
