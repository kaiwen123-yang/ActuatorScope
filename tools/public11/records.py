"""Access verified public telemetry, never devices. Raw objects stay outside Git."""
import csv
import hashlib
import io
import json
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    b = path.read_bytes()
    require(sha(b) == expected, path.name + " SHA-256 mismatch")
    return b


@dataclass
class Record:
    key: str
    group: str
    t: np.ndarray
    q: np.ndarray
    u: np.ndarray
    aux: np.ndarray
    digest: str
    # Optional independent, pre-existing reference. Never calculated from test feedback.
    reference: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def emps(root):
    b = checked(root / "emps_g.zip", "f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        paths = ["DATA_EMPS.mat", "DATA_EMPS_PULSES.mat"]
        a, v = [loadmat(io.BytesIO(z.read(p))) for p in paths]
        require(np.max(np.abs(a["qg"] - v["qg"])) < 1e-12, "different qg")
        require(np.max(np.abs(a["t"] - v["t"])) < 1e-6, "different grid")
        for p, d in zip(paths, (a, v)):
            # Nominal replay of the train reference by sample number, with a 1 ms clock.
            require(np.max(np.abs(d["t"][:, 0] - np.arange(len(d["t"])) / 1000)) < 1e-6, p)
            yield Record(p, "source" if p == paths[0] else "pulses",
                         np.arange(len(d["t"])) / 1000, d["qm"], d["qg"], d["vir"],
                         sha(z.read(p)), reference=a["qg"])


def ced(root):
    b = checked(root / "ced_u.zip", "4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        data = loadmat(io.BytesIO(z.read("DATAUNIF.MAT")))
        for key in ("11", "12"):
            for group, ix in (("source", slice(0, 400)), ("suffix", slice(400, 500))):
                y = data["z" + key][ix]
                u = data["u" + key][ix]
                yield Record(key + "-" + group, group, np.arange(len(y)) / 50, y, u,
                             np.empty((len(y), 0)), sha(np.c_[y, u].tobytes()),
                             meta={"block": key})


class _Arrays(pickle.Unpickler):
    """Only after verifying the exact bytes of the pinned object array."""

    def find_class(self, module, name):
        import numpy._core.multiarray as ma
        allowed = {("numpy.core.multiarray", "_reconstruct"): ma._reconstruct,
                   ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        return allowed[(module, name)]


def pace(root):
    name = "pace_data/1_in_air/single_drive/trajectories.npy"
    with zipfile.ZipFile(root / "pace_slice.zip") as z:
        require(z.getinfo(name).file_size == 682316021, "PACE member length")
        b = z.read(name)
    require(sha(b) == "4e9c9d9294f88d0ccc6bd67ac4f61fa63ce16bf65da47a14dd272f3f6a9eba57",
            "PACE SHA-256 mismatch")
    stream = io.BytesIO(b)
    del b
    require(np.lib.format.read_magic(stream) == (1, 0), "PACE NPY version")
    require(np.lib.format.read_array_header_1_0(stream) == ((), False, np.dtype("O")), "PACE header")
    raw = _Arrays(stream).load().item()
    del stream
    for load, modes in sorted(raw.items()):
        for gain, d in sorted(modes.items()):
            a = np.column_stack([d[k].ravel() for k in ("time", "dof_pos", "des_dof_pos",
                                                        "dof_vel", "current_q")])
            yield Record(load + "-" + gain, load, a[:, 0], a[:, 1:2], a[:, 2:3],
                         a[:, 3:], sha(a.tobytes()), meta={"gain": gain})


def bam(root, name):
    digests = {"xl330": "d308d126585235264cd4045b4702e35992fe36a9bb6b4a280987ba6ae5f09546",
               "sts": "1410a376d2b9bf3ce708e412c1816efbf269a5b1c01695c00c005bb4a0937bde"}
    b = checked(root / (name + ".zip"), digests[name])
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for f in sorted(z.namelist()):
            if not f.endswith(".json"):
                continue
            raw = z.read(f)
            d = json.loads(raw)
            cols = ("timestamp", "position", "goal_position", "speed", "load", "torque_enable")
            a = np.array([[e[k] for k in cols] for e in d["entries"]], dtype=float)
            active = np.all(a[:, -1] == 1)
            yield Record(Path(f).stem, d["trajectory"], a[:, 0], a[:, 1:2], a[:, 2:3], a[:, 3:],
                         sha(raw), meta={"gain": d["kp"], "mass": d["mass"], "length": d["length"],
                                         "enabled": int(active)})


def nad(na, arm):
    specs = {"omx": (4, "goal_pos", ["current"]), "so101": (5, "goal_pos", ["load"]),
             "franka": (7, "cmd_pos", ["tau", "motor_pos", "motor_vel"])}
    n, goal, drives = specs[arm]
    seen = set()
    folders = {"omx": ["weight", "force_unlabeled", "force_sensor", "motor_condition"],
               "so101": ["so101"], "franka": ["franka"]}[arm]
    for folder in folders:
        for part in ("train", "validation"):
            for p in sorted((na / "data" / folder).glob("**/" + part + "/*.csv")):
                raw = p.read_bytes()
                digest = sha(raw)
                if digest in seen:
                    require(folder == "motor_condition" and "pick_place_empty/" in p.as_posix(),
                            "unaccounted duplicate")
                    continue
                seen.add(digest)
                cols = ["timestamp"] + [f"{k}{i+1}" for k in ["pos", goal] + drives for i in range(n)]
                rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
                head = [k.strip() for k in next(rows)]
                ids = [head.index(k) for k in cols]
                a = np.array([[float(row[i]) for i in ids] for row in rows])
                rel = p.relative_to(na / "data").as_posix()
                if arm == "franka":
                    group = p.name.split("_")[0]
                elif folder in ("weight", "so101"):
                    group = "pick" if "pick" in rel else "lift"
                elif folder == "motor_condition":
                    group = "degrade" if "degrade" in rel else "normal"
                else:
                    group = folder
                yield Record(rel, group, a[:, 0], a[:, 1:1+n], a[:, 1+n:1+2*n],
                             a[:, 1+2*n:], digest, meta={"part": part})


def ur5(root):
    conditions = ("half16", "full16", "half45", "full45", "cold_half45", "cold_full45")
    for i in range(1, 19):
        f = root / f"nist{i}.csv"
        b = f.read_bytes()
        # Public files are written as tuples of Python lists. Read only the numeric prefix.
        vals = [np.fromstring(row.split(b"]", 5)[0].strip(b"(["), sep=",") for row in b.splitlines()]
        require(all(len(v) == 1 for v in vals), "UR5 clock")
        def axis(j):
            a = np.array([np.fromstring(row.split(b"]", j+1)[j].strip(b" ,["), sep=",")
                          for row in b.splitlines()])
            require(a.shape == (len(vals), 6), "UR5 columns")
            return np.deg2rad(a)
        yield Record(f.stem, conditions[(i-1)//3], np.array(vals)[:, 0], axis(2), axis(1),
                     np.empty((len(vals), 0)), sha(b))


def kr300(root):
    specs = Path(__file__).with_name("kr_sha256.txt").read_text(encoding="ascii").splitlines()
    require(len(specs) == 12, "KR300 manifest")
    for i, row in enumerate(specs):
        digest, name = row.split()
        raw = checked(root / "kr300" / "raw_data" / name, digest)
        d = loadmat(io.BytesIO(raw), simplify_cells=True)
        require(d["recording_ok"] == 1 and not np.any(d["q_se_meas"][3:]), "encoder contract")
        t = d["time"]
        require(len(t) == 90881 and np.max(np.abs(np.diff(t)-.004)) < 1e-8, "KR300 clock")
        motor, secondary, ref = (np.deg2rad(d[k].T) for k in ("q_mot_meas", "q_se_meas", "q_ref"))
        q = np.c_[secondary[:, :3], motor[:, 3:]]
        # Only the first three axes have an independent secondary encoder.
        aux = np.c_[d["tau_meas"].T, motor[:, :3]-secondary[:, :3]]
        lag = 45453
        np.testing.assert_array_equal(ref[:-lag], ref[lag:])
        for j in range(3):
            # A 15100-sample interior panel fits in both copies of every command.
            start = 15151*j
            ix = start + np.arange(15100)
            parent = f"block{i+1:02d}-{j+1}"
            for rep in (0, 1):
                take = ix + rep*lag
                yield Record(parent + f"-r{rep+1}", "source" if i < 11 else "last_block",
                             t[take], q[take], ref[take], aux[take],
                             sha(np.c_[t[take], q[take], ref[take], aux[take]].tobytes()),
                             meta=dict(block=i+1, parent=parent, repeat=rep+1,
                                       start=int(take[0]), file_sha=digest))
