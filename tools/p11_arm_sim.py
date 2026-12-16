"""AS-P11I. Free-space PiPER-H simulation only. Never connects to hardware.

python -B -m tools.p11_arm_sim --fetch --parents 8
python -B -m tools.p11_arm_sim --parents 384 --resume --jobs 2
"""
import argparse
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from tools.bench.replay import ROOT, check, write_table


REV = "680fa925cd00db7e2628563d2edc5540963045de"
BASE = "https://raw.githubusercontent.com/agilexrobotics/agx_arm_urdf/" + REV + "/piper_h/urdf/"
SOURCES = {
    "piper_h_description.urdf": "e4a25bf410c2ec9529abeeb11df7e2e95fccf6e52d3224bf318c6c5763a409a8",
    "piper_h_with_gripper_description.xacro": "b8b6a18a99d0991c78164a6c587a59c22012354828107e1af1bdc42d684429ec",
}
ORDER = [f"joint{i+1}" for i in range(6)]
MOTIONS = ("single", "staggered", "full")
SPLITS = ["train"]*6 + ["same_law", "payload", "posture", "frequency", "waveform", "combined"]
LEAD = np.array([0, -30, -15, 15, 30, 45, 60]) / 1000
STATE = mj.mjtState.mjSTATE_INTEGRATION
TCP = np.array([0., 0., .1425])  # 4.5 mm flange + nominal finger origin in fixed gripper


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets(directory, fetch):
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, digest in SOURCES.items():
        path = directory/name
        if fetch and not path.exists():
            with urlopen(BASE+name, timeout=60) as response:
                blob = response.read(100000)
            check(hashlib.sha256(blob).hexdigest() == digest, "asset download hash")
            with path.open("xb") as f:
                f.write(blob)
        check(sha(path) == digest, "model hash mismatch")
        part = ET.parse(path).getroot()
        check(part.get("name") == "piper_h", "wrong model")
        parts.append(part)
    body, hand = parts
    # No Xacro execution. These two pinned files contain one direct include and static links.
    check(len(hand.findall("{*}include")) == 1 and
          hand.find("{*}include").get("filename").endswith("/piper_h_description.urdf"),
          "unexpected include")
    body.extend(list(hand.findall("link")) + list(hand.findall("joint")))
    for link in body.findall("link"):
        for kind in ("visual", "collision"):
            for child in link.findall(kind):
                link.remove(child)
    for joint in body.findall("joint"):
        if joint.get("type") == "prismatic":
            joint.set("type", "fixed")
            for child in list(joint):
                if child.tag not in ("parent", "child", "origin"):
                    joint.remove(child)
    return body


def fk(urdf, q):
    """Independent URDF transform product for the nominal closed-gripper point."""
    R, p = np.eye(3), np.zeros(3)
    for i, name in enumerate(ORDER):
        j = urdf.find(f"./joint[@name='{name}']")
        check(j.find("parent").get("link") == (f"link{i}" if i else "base_link") and
              j.find("child").get("link") == f"link{i+1}", "wrong parent or child")
        origin = j.find("origin")
        p += R @ np.fromstring(origin.get("xyz"), sep=" ")
        a = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        R = R @ Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        R = R @ Rotation.from_rotvec(a*q[i]).as_matrix()
    return p + R @ TCP


def model(source, load):
    robot = deepcopy(source)
    if load:
        # Synthetic sphere at the nominal tip. No mesh, collision, or contact.
        inertia = 0.4*load*.03**2
        robot.append(ET.fromstring(f"""<link name="extra"><inertial><mass value="{load}"/>
        <inertia ixx="{inertia}" iyy="{inertia}" izz="{inertia}" ixy="0" iyz="0" ixz="0"/>
        <origin xyz="0 0 0" rpy="0 0 0"/></inertial></link>"""))
        robot.append(ET.fromstring("""<joint name="extra_fixed" type="fixed">
        <parent link="gripper_base"/><child link="extra"/><origin xyz="0 0 0.138" rpy="0 0 0"/>
        </joint>"""))
    m = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    check(m.nv == m.nq == 6 and [m.joint(i).name for i in range(6)] == ORDER, "joint order")
    m.opt.timestep = .001
    m.dof_armature[:] = [.022, .022, .015, .005, .005, .003]
    m.dof_damping[:] = [.11, .1, .1, .05, .04, .04]
    return m


def tcp(d):
    return d.body("link6").xpos + d.body("link6").xmat.reshape(3, 3) @ TCP


def verify_physics(src, out):
    checks = []
    for load in (0., .15, .3, .55):
        m = model(src, load)
        d = mj.MjData(m)
        expected = sum(float(l.find("inertial/mass").get("value")) for l in src.findall("link")
                       if l.get("name") not in ("world", "base_link", "gripper_link")) + load
        check(abs(m.body_mass.sum()-expected) < 1e-8, "inertial mass dropped")
        delta, mineig = [], []
        for q in np.random.default_rng(4104).uniform(*m.jnt_range.T, size=(32, 6)):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            delta.append(np.linalg.norm(tcp(d)-fk(src, q)))
            M = np.empty((6, 6))
            mj.mj_fullM(m, M, d.qM)
            mineig.append(np.linalg.eigvalsh(M).min())
        check(max(delta) < 1e-8 and min(mineig) > 0, "kinematics or inertia")
        checks.append(dict(revision=REV, mujoco=mj.__version__, joints="_".join(ORDER),
                           payload_kg=load, moving_mass_kg=m.body_mass.sum(),
                           checks=len(delta), worst_fk_m=max(delta), min_inertia_kg_m2=min(mineig)))
    write_table(out/"p11_arm_geometry.csv", checks)


class Servo:
    """Synthetic position loop. External state is snapshotted with MuJoCo integration state."""
    def __init__(self, m, q, rng):
        self.m, self.d = m, mj.MjData(m)
        self.d.qpos[:] = q
        self.queue = np.tile(q, (int(rng.integers(1, 5)), 1))
        self.filtered, self.memory = q.copy(), np.zeros(6)
        self.p = np.array([90., 130., 98., 20., 18., 12.])*rng.uniform(.8, 1.2, 6)
        self.damp = np.array([6., 10., 6., .9, .7, .45])*rng.uniform(.8, 1.2, 6)
        self.limit = np.array([12., 21., 14., 4., 4., 3.])*rng.uniform(.8, 1.2)
        self.alpha = rng.uniform(.10, .25)
        self.rng = rng

    def freeze(self):
        state = np.empty(mj.mj_stateSize(self.m, STATE))
        mj.mj_getState(self.m, self.d, state, STATE)
        return state, self.queue.copy(), self.filtered.copy(), self.memory.copy(), self.rng.bit_generator.state

    def restore(self, snap):
        state, q, u, I, random_state = snap
        mj.mj_setState(self.m, self.d, state, STATE)
        self.queue[:], self.filtered[:], self.memory[:] = q, u, I
        self.rng.bit_generator.state = random_state

    def run(self, commands, record):
        m, d = self.m, self.d
        angles, clips = np.empty_like(commands), 0
        jitter = self.rng.normal(0., .0005, commands.shape)
        for k, cmd in enumerate(commands):
            mj.mj_step1(m, d)
            self.filtered += self.alpha*(self.queue[0]-self.filtered)
            self.queue[:-1], self.queue[-1] = self.queue[1:], cmd
            error = self.filtered-d.qpos
            # The plant alone uses internal feedback and feedforward. Neither is a network input.
            effort = (self.p * (error+self.memory) - self.damp*d.qvel + .95*d.qfrc_bias
                      - .035*np.tanh(d.qvel/.04) + jitter[k])
            actuator = np.clip(effort, -self.limit, self.limit)
            self.memory += .0007*error + .05*(actuator-effort)/self.p
            clips += int(np.any(actuator != effort))
            d.qfrc_applied[:] = actuator
            mj.mj_step2(m, d)
            angles[k] = d.qpos
        check(np.isfinite(angles).all() and not d.warning.number.any(), "unstable simulation")
        if not record:
            return angles
        mj.mj_kinematics(m, d)
        return angles, tcp(d), clips


def sample(i, m, split, rng):
    pose = np.array([.1, .55, -.65, .15, -.2, .2]) if split in ("posture", "combined") else (
        np.array([-.2, 1.4, -1.65, .4, .25, -.25]))
    pose += rng.uniform(-.15, .15, 6)
    t = np.arange(-600, 200)[:, None]*.001
    rate = rng.uniform(1.65, 2.1) if split in ("frequency", "combined") else rng.uniform(.7, 1.45)
    phase = rng.uniform(0, 2*np.pi)+np.arange(6)*rng.uniform(.6, 1.2)
    amp = rng.uniform(.04, .09, 6)
    angle = t*(2*np.pi*rate)*rng.uniform(.85, 1.15, 6)+phase
    wave = np.sin(angle)
    if split in ("waveform", "combined"):
        wave = np.tanh(1.8*wave)
    path = amp*wave
    lead = np.gradient(path, .001, axis=0)
    j = int(rng.integers(0, 6))
    for n, mode in enumerate(MOTIONS):
        # Same drive and disturbance seeds within parent across the three motion contexts.
        local_rng = np.random.default_rng([4120, i])
        use = np.zeros(6)
        use[j] = 1
        if n == 1:
            use[j+1 if j < 5 else j-1] = 1
        if n == 2:
            use[:] = 1
        goals = pose + path*use
        plans = goals[600:] + LEAD[:, None, None]*(lead[600:]*use)
        servo = Servo(m, goals[0], local_rng)
        actual = servo.run(goals[:600], False)
        observed = np.round((actual[2::5]+local_rng.normal(0, .0001, (120, 6)))*1e4)/1e4
        # Packet at the end of ms 5,10,...600 carries the angle sampled two ms earlier.
        snap = servo.freeze()
        def forecast(plan):
            servo.restore(snap)
            return servo.run(plan, True)
        Y, tips, clips = map(np.asarray, zip(*(forecast(p) for p in plans)))
        delay = len(servo.queue)
        check((Y[:, :delay] == Y[0, :delay]).all(), "queue causality")
        repeat, tip, _ = forecast(plans[0])
        check(np.array_equal(Y[0], repeat) and np.array_equal(tips[0], tip), "replay disagreement")
        changed = plans[1].copy()
        changed[110:, 0] += .005
        check(np.array_equal(forecast(changed)[0][:110+delay], Y[1, :110+delay]), "prefix leak")
        check(np.all(Y > m.jnt_range[:, 0]) and np.all(Y < m.jnt_range[:, 1]), "outside joint limits")
        yield dict(received=observed, sent=goals[:600], commands=plans, reference=goals[600:],
                   response=Y, tip=tips, clipped_steps=clips, delay_ms=delay, primary=j)


def generate(args):
    i, cache, src, signature = args
    path = cache/f"parent_{i:04}.npz"
    stamp = path.with_suffix(".done")
    if stamp.exists():
        info = json.loads(stamp.read_text())
        check(info["signature"] == signature and info["sha256"] == sha(path)
              and info["parent"] == i and info["exit"] == 0, "old/mutated output, use another --cache")
        return info
    check(not path.exists(), "orphaned output, use another --cache")
    split = SPLITS[i % len(SPLITS)]
    rng = np.random.default_rng([411216, i])
    load = .55 if split in ("payload", "combined") else rng.choice([0., .15, .30])
    rows = list(sample(i, model(src, load), split, rng))
    batch = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    partial = path.with_suffix(".pending.npz")
    np.savez(partial, parent=i, split=split, payload_kg=load, **batch)
    digest = sha(partial)
    partial.replace(path)
    info = dict(signature=signature, parent=i, split=split, payload_kg=load, sha256=digest,
                exit=0, branches=len(rows)*len(LEAD), exact_replays=len(rows))
    stamp.write_text(json.dumps(info))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT/"local")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--cache", type=Path, default=ROOT/"local/p11/h_sim")
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--parents", type=int, choices=range(1, 10000), metavar="N", default=8)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    src = assets(a.assets, a.fetch)
    verify_physics(src, a.out)
    signature = hashlib.sha256(json.dumps([sha(Path(__file__)), SOURCES, mj.__version__,
                                           np.__version__, sys.version]).encode()).hexdigest()
    a.cache.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        check(not list(a.cache.glob("parent_*")), "use --resume")
    args = [(i, a.cache, src, signature) for i in range(a.parents)]
    manifest = []
    with mp.Pool(a.jobs) as pool:
        for n, info in enumerate(pool.imap(generate, args), 1):
            manifest.append(info)
            (a.cache/".heartbeat").write_text(json.dumps(dict(completed=n, total=a.parents,
                                                               time=time.time(), pid=os.getpid())))
            if n % 12 == 0 or n == a.parents:
                print("PiPER-H simulation", n, "/", a.parents, flush=True)
    write_table(a.out/"p11_arm_parents.csv", manifest)


if __name__ == "__main__":
    main()
