"""Optional public-data preparation into a private external directory.

Only downloads the named sources. No third-party code is loaded or run.
For restricted networks, acquire the same objects on another permitted host.
"""
import argparse
import csv
import hashlib
import time
import urllib.request
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACE = ("https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
        "4939743e-8a89-40e9-ac78-8e98331c729c/content")
KITCHEN = ("https://huggingface.co/datasets/Joseph-Yin-2004/UniTraj/resolve/"
           "d6d4990a777b3bf855e42e65cfcd4f625b5e6a9b/bet.tar")
BAM = "https://huggingface.co/buckets/Gregwar/bam_data/resolve/"
SINGLE = {
    "emps": ("emps_g.zip", "https://drive.usercontent.google.com/download?"
             "id=1zwoXYa9-3f8NQ0ohzmjpF7UxbNgRTHkS&export=download&confirm=t",
             "f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59"),
    "ced": ("ced_u.zip", "https://uu.diva-portal.org/smash/get/diva2:1165531/FULLTEXT01.zip",
            "4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e"),
    "xl330": ("xl330.zip", BAM+"xl330_raw.zip?download=true",
              "d308d126585235264cd4045b4702e35992fe36a9bb6b4a280987ba6ae5f09546"),
    "sts": ("sts.zip", BAM+"feetech_sts3215_raw.zip?download=true",
            "1410a376d2b9bf3ce708e412c1816efbf269a5b1c01695c00c005bb4a0937bde"),
    "kr300": ("kr.rar", "https://fdm-fallback.uni-kl.de/TUK/FB/MV/WSKL/0001/"
              "Robot_Identification_Benchmark_With_Raw_Data.rar",
              "9011509cf901dcb50a8de1e4a5a0fcf6cb8bed2f64945ba0fbbfb8e0b54886fe"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(dst, url, expected, offset=0, length=None):
    """HTTP range verified including its start. Partial files resume on retry."""
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        if digest(dst) != expected:
            raise ValueError(f"unrecognized existing file {dst.name}")
        return
    tmp = dst.with_suffix(dst.suffix+".partial")
    for attempt in range(4):
        n = tmp.stat().st_size if tmp.exists() else 0
        if length and n == length:
            break
        headers = {"User-Agent": "ActuatorScope-P11 research data verification"}
        if n or length:
            headers["Range"] = f"bytes={offset+n}-" + (str(offset+length-1) if length else "")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if "Range" in headers and (r.status != 206 or
                                          not r.headers.get("Content-Range", "").startswith(f"bytes {offset+n}-")):
                    raise ValueError("unexpected range")
                with tmp.open("ab") as f:
                    for block in iter(lambda: r.read(2**20), b""):
                        f.write(block)
            if length is None or tmp.stat().st_size == length:
                break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    if digest(tmp) != expected:
        raise ValueError(f"SHA-256 mismatch {dst.name}")
    tmp.replace(dst)


def get(root, source):
    if source == "kr300":
        # A verified unpacked copy is already the full input to records.kr300.
        # Do not retrieve a second representation of those data from the archive.
        folder = root / "kr300" / "raw_data"
        manifest = (HERE / "kr_sha256.txt").read_text(encoding="ascii").splitlines()
        files = [line.split() for line in manifest]
        if len(files) == 12 and all((folder / name).is_file() for _, name in files):
            for expected, name in files:
                if digest(folder / name) != expected:
                    raise ValueError(f"KR300 SHA-256 mismatch: {name}")
            return
    if source in SINGLE:
        name, url, expected = SINGLE[source]
        fetch(root / name, url, expected)
    elif source == "ur5":
        with (HERE.parents[1] / "results/p11_public_inputs.csv").open(encoding="utf-8") as f:
            pins = {r["record"]: r["sha256"] for r in csv.DictReader(f) if r["dataset"] == "ur5"}
        for i in range(18):
            speed = "full" if (i//3) % 2 else "half"
            load = 16 if i < 6 else 45
            temp = "coldstart" if i >= 12 else ""
            tail = "-0" if i == 3 else ""
            u = f"https://www.nist.gov/document/ur5testresult{temp}{speed}speedpayload{load}lb{i%3+1}csv{tail}"
            fetch(root / f"nist{i+1}.csv", u, pins[f"nist{i+1}"])
    elif source == "ur10":
        with (HERE / "ur_files.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                u = f"https://data.mendeley.com/public-files/datasets/xsnpgfz5mb/files/{r['file_id']}/file_downloaded"
                fetch(root / "ur10" / r["folder"] / r["filename"], u, r["sha256"])
    elif source == "unitraj":
        indices = [("observations_seq", 1536, 111117248,
                    "3dd97af78c09290ea3cf4a2e640ab6b9e8827026fdc7f4e4974d4af6644fb49a"),
                   ("actions_seq", 397867008, 16667696,
                    "8cd82a81135de64739ff14751fb7fa5874583b84b764c7460e9a02775267d6d1"),
                   ("existence_mask", 485703680, 1852080,
                    "22de4c4ab90a7b5f7ebad4449e15f704fc38fcfddae523922938e8fc2b33579c")]
        for name, offset, size, expected in indices:
            fetch(root / (name+".npy"), KITCHEN, expected, offset, size)
    elif source == "pace":
        # Exact member byte interval in the specified ETH v1 archive. Copy the
        # ZIP directory separately so the standard reader can verify its CRC.
        path = root / "pace_slice.zip"
        member = "pace_data/1_in_air/single_drive/trajectories.npy"
        if not path.exists():
            root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".zip.partial")
            with tmp.open("r+b" if tmp.exists() else "xb") as f:
                for start, hi in ((17887385, 350618523), (2313171869, 2314171868)):
                    lo = max(start, f.seek(0, 2))
                    while lo <= hi:
                        end = min(lo+2**24-1, hi)
                        req = urllib.request.Request(PACE, headers={"Range": f"bytes={lo}-{end}"})
                        with urllib.request.urlopen(req, timeout=60) as r:
                            if r.headers.get("Content-Range") != f"bytes {lo}-{end}/2314171869":
                                raise ValueError("wrong PACE slice")
                            f.seek(lo)
                            for block in iter(lambda: r.read(2**20), b""):
                                f.write(block)
                            if f.tell() != end+1:
                                raise ValueError("incomplete PACE slice, retry to resume")
                            lo = end+1
            tmp.replace(path)
        with zipfile.ZipFile(path) as z:
            h = hashlib.sha256(z.read(member)).hexdigest()
        if h != "4e9c9d9294f88d0ccc6bd67ac4f61fa63ce16bf65da47a14dd272f3f6a9eba57":
            raise ValueError("wrong PACE NPY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("sources", nargs="+", choices=[*SINGLE, "ur5", "ur10", "unitraj", "pace"])
    args = parser.parse_args()
    for source in args.sources:
        get(args.raw, source)
        print("verified", source, flush=True)
