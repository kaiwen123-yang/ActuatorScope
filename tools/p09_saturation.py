"""AS-P09. Reconstruct the *simulated* P08H/N plant and audit clipping and action choice.

Run from the repository root: python -B tools/p09_saturation.py [--write]
Uses Python 3 and NumPy only. No hardware, weights, local MAT files or v1 labels.
Reimplements matlab/p08_generate.m and matlab/+ascope/{parameters,current_loop}.m
for exactly the P08H/N design. Every original command, reference, plan array and
seven-branch q array must pass the original SHA-256 before results are published.
This is a retrospective diagnostic. It does not reconstruct packet noise, sensor
observations or trained predictions. See check_inputs for the matching check.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
DEST = OUT / "p09_saturation.csv"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<f4").tobytes(order="F")).hexdigest()


def load_table(name):
    with (OUT / ("p08_" + name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def commands(row, amplitude):
    """Rebuild the complete parent waveform before its single-precision conversion."""
    rand = np.random.RandomState(int(row["seed"])).rand
    q0 = .06 * (rand() - .5)
    duration = int(row["duration_ms"])
    start = 600 - int(row["common_ms"]) - duration
    sign = int(row["reversal_sign"])
    u = np.full(600, q0)
    if int(row["moving"]):
        velocity = (2 * (rand() > .5) - 1) * (.35 + .55 * rand())
        omega = 2 * np.pi * (.6 + .8 * rand())
        ramp = .5 - .5 * np.cos(np.pi * np.minimum(1, np.arange(start) / 120))
        u[:start] += velocity / omega * np.sin(omega * ((np.arange(start)-start)*.001)) * ramp
    if int(row["strong"]):
        peak, hold = .31 + .15 * rand(), .37 + .15 * rand()
    else:
        peak, hold = .06 + .023 * rand(), .048 + .017 * rand()
    t = np.arange(1, duration+1) / (duration+1)
    pivot = .18 + .18 * rand()
    z = np.minimum(t / pivot, (1-t) / (1-pivot))
    pulse = .2 + .8 * z**2 * (3-2*z)
    u[start:start+duration] -= sign * peak * (pulse if row["member"] == "A" else pulse[::-1])
    u[start+duration:] -= sign * hold
    t = np.arange(200) * .001
    if int(row["waveform"]) == 1:
        omega = 2 * np.pi * (.55 + .85 * rand())
        ref = q0 + sign * (.22 + .32 * rand()) / omega * np.sin(omega*t)
    else:
        turn = .07 + .04 * rand()
        z = np.minimum(t/turn, (.2-t)/(.2-turn))
        ref = q0 + sign * (.015+.025*rand()) * z**2 * (3-2*z)
    bins = np.arange(200) // 17
    envelope = np.array([.5, 1, .5]+[0]*9)[bins, None]
    plans = ref[bins*17, None] + amplitude * envelope * np.array([0, 1, -1, 3, -3, 5, -5])
    for key, x in (("command", u), ("reference", ref), ("plans", plans)):
        require(digest(x) == row[key+"_sha256"], row["trace_id"] + " " + key)
    return np.vstack((np.tile(u[:, None], (1, 7)), plans)), ref


def check_inputs(tag, rows):
    """Check all 200x8 public past digests and the existing six-channel equality flags.

    Equality of full hashes is stronger than equality within the observable window.
    Unequal hashes alone would not establish inequality of the visible channels.
    """
    key = lambda r: (r["parent_id"], r["member"])
    require(len(rows) == 256 and len(set(map(key, rows))) == 128, "pair layout")
    for i, (a, b) in enumerate(zip(rows[:128], rows[128:])):
        require(key(a) == key(b) and a["member"] == "AB"[i % 2], "pair ordering")
        require(a["firmware"] == "base" and b["firmware"] == "limit80", "object ordering")
        for k in ("strong", "command_sha256", "reference_sha256", "plans_sha256", "obs_seed"):
            require(a[k] == b[k], "input matching " + k)
    same = {(a["parent_id"], a["member"]): a["past_sha256"] == b["past_sha256"]
            for a, b in zip(rows[:128], rows[128:])}
    flag = "same" if tag == "hidden" else "matched"
    ledger = load_table("hidden_pairs" if tag == "hidden" else "repeat_records")
    require(set(same) == {(r["parent"], r["member"]) for r in ledger}, "missing keys")
    for r in ledger:
        require(int(r[flag]) == same[r["parent"], r["member"]], "visible match discrepancy")
        if tag == "repeat":
            require(r["tie"] == r["matched"], "tie and match differ for P08N")
    return np.array([same[key(r)] for r in rows[:128]])


def plant(cmd, ratio, hz, limit, *, reset=None, telemetry=None, override_inner=None):
    """Pre-step telemetry at k, one tick of command delay, q output at k+1."""
    require(reset in (None, "outer", "inner", "friction", "inner_vi", "inner_rx"),
            "unknown cut intervention")
    if telemetry is not None:
        require(telemetry.shape == (600, cmd.shape[1], 2) and telemetry.dtype.kind == "f",
                "need floating [600, histories, 2] telemetry array")
    if override_inner is not None:
        override_inner = np.asarray(override_inner, float)
        require(reset is None and override_inner.shape == (cmd.shape[1],)
                and np.isfinite(override_inner).all(), "invalid inner override")
    K, L, R = .5994, 676e-6/2, .595/2
    inertia = .006 * ratio
    kp, ki = 2 * np.pi * hz * L, 2 * np.pi * hz * R
    dt = .001/16
    x = np.zeros((8, *cmd.shape[1:]))
    x[[1, 3]] = cmd[0]
    outer = np.zeros(cmd.shape[1:])
    inner = outer.copy()

    def ode(y, voltage):
        i, a, v, q, w, memory, heat, sensed_i = y
        resistance = R * (1 + .0039 * heat)
        g = np.tanh((a-q)/.0006)
        torque = 160 * ((a-q)-.0006*g) + .28 * g**2 * (v-w)
        dz = v - np.abs(v)*14*memory / (.08 + (.125-.08)*np.exp(-(v/.12)**2))
        dv = ((K*i-(.012*v+14*memory))-torque) / (243.5e-7 * 6**2)
        return np.stack(((voltage-resistance*i-K*v)/L, v, dv, w, torque/inertia, dz,
                         (resistance*i**2-.45*heat)/12, (i-sensed_i)/80e-6))

    q = np.empty((200, *cmd.shape[1:]))
    raw = np.empty_like(cmd)
    voltage_clip = np.zeros_like(cmd, dtype=bool)
    for k in range(800):
        if telemetry is not None and k < 600:
            telemetry[k, :, 0] = x[1, :, 0]
            telemetry[k, :, 1] = x[7, :, 0]
        # Idealized packet proxy only. At host t=599 with fixed one-tick age,
        # the latest available rotor angles are from 597/598 and current from 598.
        # Quantization matches the nominal step sizes; no jitter or random noise.
        if reset == "inner_rx" and k == 597:
            previous_angle = np.rint(x[1]/1e-4)*1e-4
        if reset == "inner_rx" and k == 598:
            speed_rx = (np.rint(x[1]/1e-4)*1e-4 - previous_angle)/.001
            current_rx = np.rint(x[7]/.01)*.01
            estimate_rx = K*speed_rx + R*current_rx
        if k == 600:
            # Optional simulation-only intervention after history, before t=600 update.
            # The audit table always uses the unmodified plant.
            if override_inner is not None:
                inner[:] = override_inner[:, None]
            elif reset == "outer":
                outer.fill(0.)
            elif reset == "inner":
                inner.fill(0.)
            elif reset == "inner_vi":
                inner[:] = K*x[2] + R*x[0]
            elif reset == "inner_rx":
                inner[:] = estimate_rx
            elif reset == "friction":
                x[5].fill(0.)
            cut = np.concatenate((x, outer[None], inner[None]))
            require((cut == cut[:, :, :1]).all(), "unequal branch initial states")
        e = cmd[max(0, k-1)] - x[1]
        raw[k] = 28 * e - .65 * x[2] + outer
        clipped = np.clip(raw[k], -limit, limit)
        for _ in range(4):
            err = clipped / K - x[7]
            request = kp * err + inner
            V = np.clip(request, -12, 12)
            voltage_clip[k] |= request != V
            inner += .00025 * (ki*err + 900*(V-request))
            for _ in range(4):
                a = ode(x, V)
                b = ode(x + dt/2*a, V)
                c = ode(x + dt/2*b, V)
                d = ode(x + dt*c, V)
                x += dt/6 * (a + 2*b + 2*c + d)
        outer += .001 * (85*e + 18*(clipped - raw[k]))
        if k >= 600:
            q[k-600] = x[3]
    require((q[0] == q[0, :, :1]).all(), "noncausal first output")
    return q.astype(np.float32), raw, voltage_clip, cut[:, :, 0]


def prepare(tag, seed):
    rows = load_table(tag)
    same = check_inputs(tag, rows)
    strong = np.array([int(r["strong"]) for r in rows], bool)
    limit = np.array([float(r["limit_Nm"]) for r in rows])[:, None]
    require(all(r["delay_ms"] == "1" and r["integrator"] == "backcalc"
                and r["kp"] == "28" and r["friction_scale"] == "1" for r in rows), "plant changed")
    # The two randperm calls occupy the first 128 draws in this frozen design.
    # Recover unrounded parameters, since the CSV only gives decimal printouts.
    rng = np.random.RandomState(seed).rand(384)

    def physical(name, full):
        col = np.tile(np.repeat(full, 2), 2)
        require(np.max(np.abs(col-[float(r[name]) for r in rows])) < 1e-11, name)
        return col[:, None]

    ratio = physical("ratio", .55+.68*rng[128:192])
    hz = physical("hz", 110+210*rng[192:256])
    amp = physical("pulse_rad", .02+.02*rng[320:384])
    job = [commands(r, a) for r, a in zip(rows, amp[:, 0])]
    cmd, ref = [np.stack(xs, 1).astype(np.float32).astype(float) for xs in zip(*job)]
    return rows, same, strong, cmd, ref, ratio, hz, limit


def analyze(tag, seed):
    rows, same, strong, cmd, ref, ratio, hz, limit = prepare(tag, seed)
    q, raw, volt, cut = plant(cmd, ratio, hz, limit)
    for i, r in enumerate(rows):
        require(digest(q[:, i, :]) == r["q_sha256"], r["trace_id"] + " q mismatch")
    print(tag, "256/256 command, reference, plans and q digests passed")
    q = q.astype(float)
    effect = q[:, :, 1:] - q[:, :, :1]
    half = 500 * np.sqrt(np.mean((effect[:, :128] - effect[:, 128:])**2, axis=0))
    if tag == "hidden":
        by_key = {(r["parent"], r["member"], int(r["multiplier"])): float(r["half_gap"])
                  for r in load_table("hidden_pairs")}
        baseline = [[by_key[(r["parent_id"], r["member"], m)] for m in (1, -1, 3, -3, 5, -5)]
                    for r in rows[:128]]
        np.testing.assert_allclose(half, baseline, rtol=1e-8, atol=1e-8)
    # All seven actions and the original / +/-5 menu, scored retrospectively
    # against the original unheld 1 ms reference, as in p08_score.metrics.
    cost = 1000 * np.sqrt(np.mean((q - ref[:, :, None])**2, axis=0))
    clamp = np.abs(raw) > limit
    result = []
    for group in (False, True):
        mask = strong == group
        ix = mask[:128]
        pre = clamp[:600, mask, 0]
        count = pre.sum(0)
        parents = {r["parent_id"] for i, r in enumerate(rows) if mask[i]}
        require(len(parents) == 32 and mask.sum() == 128, "group counts")
        entry = dict(panel="P08H" if tag == "hidden" else "P08N", strong=int(group),
                     parents=len(parents), histories=int(mask.sum()), mechanism_pairs=int(ix.sum()),
                     equal_past_pairs=int(same[ix].sum()),
                     equal_cut_state_pairs=int((cut[:, :128] == cut[:, 128:]).all(0)[ix].sum()),
                     pre_outer_clipped=int((count > 0).sum()), at_599_clipped=int(pre[-1].sum()),
                     ticks_min=int(count.min()), ticks_median=float(np.median(count)),
                     ticks_max=int(count.max()), max_pre_abs_raw_Nm=np.abs(raw[:600, mask, 0]).max(),
                     pre_voltage_clipped=int(volt[:600, mask, 0].any(0).sum()),
                     full_voltage_clipped_branches=int(volt[:, mask].any(0).sum()))
        for j, mult in enumerate((1, 3, 5)):
            # Half-distance is a lower bound only where the given inputs are identical.
            subset = ix & same
            entry[f"matched_lb{mult}_mrad"] = (half[subset, 2*j:2*j+2].mean()
                                                if subset.any() else "")
        for n, ids in ((7, [0, 1, 2, 3, 4, 5, 6]), (3, [0, 5, 6])):
            c = cost[:, ids]
            winning = c.argmin(1)
            entry[f"switches{n}_pairs"] = int((winning[:128] != winning[128:])[ix].sum())
            entry[f"base_wins{n}_histories"] = int((winning[mask] == 0).sum())
            entry[f"min_margin{n}_mrad"] = np.diff(np.sort(c[mask], axis=1), axis=1)[:, 0].min()
            entry[f"oracle_gain{n}_mrad"] = (c[mask, 0]-c[mask].min(1)).mean()
        result.append(entry)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="write only the derived P09 CSV")
    args = p.parse_args()
    table = analyze("hidden", 881216) + analyze("repeat", 881221)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    if args.write:
        DEST.write_bytes(buf.getvalue().encode("utf-8"))
    require(DEST.read_text(encoding="utf-8") == buf.getvalue(), "derived CSV differs")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
