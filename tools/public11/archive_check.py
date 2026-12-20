"""Verify the local H08 archive without downloading or opening any model."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2] / "data/raw/public"
SUMS = "03aaa307714d0519789d986817a8ea0eb3d9ceb33e9803d3c2e65c71ec0f5afb"
PACE = {
    "current_trajectory_1250_hz.npy": "3cf163c2fc56bdfa8fae6009f24e870b53a5a713b046500b5f6cb813c8cadb64",
    "data.npy": "848557e50a2fbff51290ba17cde4167cffb94ddf16b06c68889af7e3521fba20",
    "trajectories.npy": "4e9c9d9294f88d0ccc6bd67ac4f61fa63ce16bf65da47a14dd272f3f6a9eba57",
    "trajectories_sim.npy": "617e55c42e2240515a97f562a4d3012db67c12a095bb94965e3c092a8763c9f3",
}


def digest(stream):
    h = hashlib.sha256()
    for b in iter(lambda: stream.read(1024*1024), b""):
        h.update(b)
    return h.hexdigest()


def select_nad(items):
    """One entry per byte-identical CSV. Preserve earlier development use."""
    groups = defaultdict(list)
    for name, key in items:
        groups[key].append(name)
    keep, exclude = [], []
    def rank(s):
        return (("train", "validation", "test").index(s.split("/")[-2]), s)
    for key, names in groups.items():
        canonical, *other = sorted(names, key=rank)
        keep.append([canonical, canonical.split("/")[-2], key])
        for name in other:
            overlap = name.split("/")[-2] != canonical.split("/")[-2]
            exclude.append([name, canonical, "split_overlap" if overlap else "same_split", key])
    return sorted(keep), sorted(exclude)


def save(path, fields, rows):
    fp = io.StringIO()
    writer = csv.writer(fp, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    data = fp.getvalue().encode("utf-8-sig")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Refusing to replace " + str(path))
        return
    with path.open("xb") as fh:
        fh.write(data)


def verify(root, export=False):
    manifest = (root/"SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != SUMS:
        raise ValueError("Expected the H08 file inventory")
    paths, sizes = {}, {}
    for line in manifest.decode("utf8").splitlines():
        pin, rel = line.split("  ", 1)
        path = root/rel
        with path.open("rb") as fp:
            if digest(fp) != pin or rel in paths:
                raise ValueError("Check failed: " + rel)
        paths[rel] = pin
        sizes[pin] = path.stat().st_size
    with zipfile.ZipFile(root/"P11/pace_slice.zip") as src:
        for name, pin in PACE.items():
            with src.open("pace_data/1_in_air/single_drive/"+name) as fp:
                if digest(fp) != pin:
                    raise ValueError("PACE member: "+name)
    nad = [(s, pin) for s, pin in paths.items() if s.startswith("NAD/data/")]
    keep, exclude = select_nad(nad)
    counts = Counter(r[1] for r in keep)
    if (len(paths), len(sizes), len(nad), counts) != (622, 611, 485, {"train":382, "validation":44, "test":48}):
        raise ValueError("H08 counts")
    if export:
        save(root/"NAD"/"unique.csv", ["path_from_public","original_split","sha256"], keep)
        save(root/"NAD"/"duplicates.csv", ["skip","retained","reason","sha256"], exclude)
    print("H08 verified", len(paths), "paths,", len(sizes), "distinct,", sum(sizes.values()), "unique bytes")
    print("NAD", counts, "excluded", Counter(x[2] for x in exclude))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    verify(args.root, args.export)
