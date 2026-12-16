"""AS-P13QF. Materialize C independently. Read existing V/H via the owning loaders."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, json_read, pin, require, save_npz, write
from .policy import forecasts, choose, reduce_costs, threshold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POP = {"C":(640, 768), "V":(512, 640), "H":(512, 1024)}


def open_source(code):
    sys.path.insert(0, str(code))
    import p13_views as views
    import p13_transfer as transfer
    require(views.CUT == 200, "different estimation cutoff")
    return views, transfer


def source_lock(work, owner, code):
    views, _ = owner
    c = views.fam.WORK / "calibration.npz"
    meta = json_read(c.with_suffix(".done"))
    require(meta["parents"] == 128 and meta["signature"][2:4] == [640, 768] and
            digest(c) == meta["output_sha256"], "calibration source")
    sig = views.signature()
    v = json_read(views.WORK/"validation"/"final.done")
    h = json_read(views.WORK/"fresh"/"final.done")
    require(v["config"]["source"] == sig and v["config"]["cut"] == 200 and v["exit"] == 0,
            "validation signature")
    require(h["code"] == dict(sig, contact=digest(code/"p13_contact.py"), converter=digest(code/"p13_transfer.py"))
            and h["exit"] == 0, "fresh signature")
    readers = {}
    for split, root, order in (("V", views.WORK/"validation", [f"part_{k:04}" for k in range(0,1024,64)]),
                               ("H", views.WORK/"fresh", [str(i) for i in range(512,1024,8)])):
        readers[split] = {k:digest(root/f"{k}.done") for k in order}
    rule = dict(cut=200, forecasts=["GN4","signed"], registrations={
        p:digest(HERE/p) for p in ("protocol.md", "policy.py", "prepare.py")},
        source=sig, C=meta, V=v, H=h, receipts=readers, numpy=np.__version__)
    return pin(work/"protocol.lock", rule)


def prepare_calibration(work, views, version, pilot):
    # p13_views.visible maps non-training data to the validation start (512).
    # Here C must use its actual 640..767 exogenous schedules.
    fam = views.fam
    src = fam.load("calibration")
    schedules = np.concatenate([fam.design(i)[0] for i in range(640, 768)])
    np.testing.assert_array_equal(schedules, src["rx"][:, :, 0])
    hidden = fam.load("calibration", True)
    np.testing.assert_array_equal(hidden["parent"], np.arange(640,768).repeat(8))
    eng = views.Engine(work/"build")
    fam._LIB = eng.lib.rollout
    local = work/"C"
    local.mkdir(exist_ok=True)
    markers = []
    for begin in range(0, 64 if pilot else 1024, 64):
        dest = local/f"part_{begin:04d}.npz"
        marker = dest.with_suffix(".done")
        if not marker.exists():
            t0 = time.monotonic()
            items = []
            for k in range(begin, begin+64):
                args = [src[field][k] for field in ("rx", "plan", "gain", "ref")]
                items.append(views.single(eng, *args, schedules[k, views.CUT:]))
            block = {key:np.stack([x[key] for x in items]) for key in views.FIELDS}
            section = slice(begin, begin+64)
            block["ref"] = (1000*src["ref"][section]).astype("f")
            # Evaluation only. No object holding the label fields enters single().
            y = views.truth49({k:hidden[k][section] for k in ("cut", "params", "plan", "gain")})
            np.testing.assert_array_equal(y[:, ::8], hidden["labels"][section])
            shaped = y.reshape(64, 7, 7, 200)
            require((shaped[:, :, :, :18] == shaped[:, :, :1, :18]).all(), "shared initial prefix")
            block["truth"] = (1000*y).astype("f")
            require(all(np.isfinite(a).all() for a in block.values()), "nonfinite calibration")
            save_npz(dest, **block)
            pin(marker, dict(protocol=version, start=begin, output=digest(dest), exit=0))
            print("computed C", begin+64, round(time.monotonic()-t0, 3), "s", flush=True)
        m = json_read(marker)
        require(m == dict(protocol=version, start=begin, output=digest(dest), exit=0), "stale C")
        markers.append(m)
        write(local/"heartbeat", dict(time=time.time(), done=begin+64))
    if not pilot:
        pin(local/"set.done", dict(protocol=version, blocks=markers, exit=0))
    print("C checked", len(markers), "blocks", flush=True)


def calibration(work):
    entries = json_read(work/"C"/"set.done")
    require(entries["exit"] == 0 and len(entries["blocks"]) == 16, "C incomplete")
    for entry in entries["blocks"]:
        src = work/"C"/f"part_{entry['start']:04d}.npz"
        require(digest(src) == entry["output"] and entry["exit"] == 0, "C checksum")
        with np.load(src, allow_pickle=False) as d:
            yield {k:d[k] for k in ("base", "signed", "weight", "ref", "truth")}


def pack(work, split, source, signature):
    folder = work/"decision"/split
    folder.mkdir(parents=True, exist_ok=True)
    markers = []
    for number, block in enumerate(source):
        path = folder/f"block_{number:03d}.npz"
        receipt = path.with_suffix(".done")
        if not receipt.exists():
            selected = choose(*forecasts(*(block[k] for k in ("base", "signed", "weight", "ref"))))
            c = np.sqrt(np.mean((block["truth"].astype(float)-block["ref"][:, None])**2, axis=-1))
            require(np.isfinite(c).all() and c.shape == (64, 49), "target shape")
            values = reduce_costs(selected, c)
            save_npz(path, **{m+"_"+f:v for m, row in values.items() for f, v in row.items()})
            pin(receipt, dict(input=signature, number=number, digest=digest(path), exit=0))
        m = json_read(receipt)
        require(m == dict(input=signature, number=number, digest=digest(path), exit=0), "invalid score block")
        markers.append(m)
        write(folder/"heartbeat", dict(time=time.time(), done=number+1))
    require(len(markers)*8 == POP[split][1]-POP[split][0], "parent count")
    pin(folder/"complete.done", dict(input=signature, split=split, exit=0, blocks=markers))
    print("checked", split, len(markers), "blocks", flush=True)


def collect(work, split):
    folder = work/"decision"/split
    stamp = json_read(folder/"complete.done")
    require(stamp["exit"] == 0 and stamp["split"] == split, "wrong split")
    blocks = []
    for i, marker in enumerate(stamp["blocks"]):
        path = folder/f"block_{i:03d}.npz"
        require(marker["number"] == i and marker["digest"] == digest(path), "invalid block")
        with np.load(path, allow_pickle=False) as z:
            blocks.append(dict(z))
    summary = {k:np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
    return {menu:{k[2:]:v for k, v in summary.items() if k.startswith(menu+"_")} for menu in ("D", "F")}


def main(args):
    owner = open_source(args.tools)
    views, transfer = owner
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    version = source_lock(work, owner, args.tools)
    print("frozen protocol", version, flush=True)
    prepare_calibration(work, views, version, args.pilot)
    if args.pilot:
        return
    pack(work, "C", calibration(work), version)
    cuts = threshold(collect(work, "C"))
    lock = pin(work/"calibration.lock", dict(protocol=version, cal=digest(work/"decision/C/complete.done"),
                                             thresholds=cuts))
    print("frozen C", lock, cuts, flush=True)
    # Only after the C lock read existing evaluation views, never regenerating them.
    pack(work, "V", views.read("validation"), lock)
    pack(work, "H", transfer.read_fresh(), lock)
    print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, default=ROOT/"tools")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args())
