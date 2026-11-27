"""Download and verify the seven published examples into a new directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

BASE = "https://raw.githubusercontent.com/pzheng460/vesuvius-ink-direction/main/depth_windows/samples"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    dest = args.destination
    if dest.exists():
        p.error("Choose a new directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tmp = Path(tmp)
        extracted = tmp / "data"
        entries = json.loads(Path(__file__).with_name("bundles.json").read_text())
        for item in entries:
            archive = tmp / item["file"]
            with (
                urlopen(f"{BASE}/{item['file']}", timeout=90) as remote,
                archive.open("wb") as local,
            ):
                shutil.copyfileobj(remote, local)
            if (
                archive.stat().st_size != item["bytes"]
                or hashlib.sha256(archive.read_bytes()).hexdigest() != item["sha256"]
            ):
                raise ValueError(f"Archive check failed for {archive.name}")
            with ZipFile(archive) as z:
                z.extractall(extracted)
            print(f"Verified {archive.name}", flush=True)
        extracted.rename(dest)


if __name__ == "__main__":
    main()
