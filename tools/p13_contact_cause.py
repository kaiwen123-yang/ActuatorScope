"""History-only checks of actuation time, cascade speed limiting and retained rate state."""
import hashlib
import json
from pathlib import Path

from p13_contact import BLOCK, LOCK, check, gates, np, plant, record
from p13_contact_precision import CAUSES, SIZE, WORK, independent_design, reference_tape
from p13_contact_precision_score import load
from p13_contact_score import save


def inspect(ids, tag):
    u, params, _, _, _, _, _ = map(np.stack, zip(*(independent_design(int(pid)) for pid in ids)))
    u = u.reshape(-1, 240)
    params = params.reshape(-1, 16)
    check(hashlib.sha256(params.tobytes()).hexdigest() == tag["raw"]["params"], "wrong drive")
    _, cut, hist = plant.simulate(plant.start(u), params, u[:, None], trace=True)
    trace = hist[:, 0]
    position, velocity, acceleration = reference_tape(trace, params, cut[:, 0])
    rotor = trace[:, :, 0]
    speed_ref = params[:, 0:1]/params[:, 1:2]*(position-rotor)
    clipped_speed = np.clip(speed_ref, -7., 7.)
    switched = trace[::2, :, 7] != trace[1::2, :, 7]
    first = switched.argmax(1)
    x = np.arange(240)
    check(np.array_equal(first, 200+params[::2, 7]), "actuation time mismatch")
    # All possible last ten sampled instants follow the first differing effective command.
    check(np.all(x[-10]-3 > first), "a last-ten observation can predate the intervention")
    rate = np.isclose(abs(velocity), params[:, 11:12], atol=1e-7, rtol=1e-7)
    ramp = np.isclose(abs(acceleration), params[:, 12:13], atol=1e-5, rtol=1e-7)
    active = x >= first[:, None]
    velocity_clip = (params[::2, 8:9] == 2) & active & (speed_ref[::2] != speed_ref[1::2])
    velocity_clip &= (clipped_speed[::2] == clipped_speed[1::2]) & (abs(clipped_speed[::2]) == 7)
    velocity_at_limit = (rate[::2] | rate[1::2]) & active
    accel_at_limit = (ramp[::2] | ramp[1::2]) & active
    gap = cut[::2, 0]-cut[1::2, 0]
    return dict(inner=velocity_clip.any(1), rate=velocity_at_limit.any(1), ramp=accel_at_limit.any(1),
                divergent_position=gap[:, 6] != 0., divergent_velocity=gap[:, 7] != 0.,
                divergent_filter=gap[:, 10] != 0., divergent_integral=gap[:, 5] != 0.,
                effective_tick=first)


def main():
    plant.WORK = WORK/"kernels"
    s = load()
    jobs = json.loads((WORK/"precision.done").read_text())["jobs"]
    parts = [inspect(np.arange(i, i+BLOCK), tag) for i, tag in zip(range(0, SIZE, BLOCK), jobs)]
    result = {k: np.concatenate([t[k] for t in parts]) for k in parts[0]}
    limits = json.loads(LOCK.read_text())["AA95_mrad"]
    rows = []
    for task in range(1, 5):
        subset = s["pid"] % 4 == task-1
        diff = gates.disjoint(gates.winners(s["J"], limits[f"free_native_{task}"]))
        for code, name in enumerate(CAUSES):
            exact = subset & (s["cause"] == code) & s["exact"]
            for label, selected in (("all", exact), ("non_tie", exact & diff)):
                lag = (s["shared_last_source"]-result["effective_tick"])[selected]
                rows.append(dict(task=task, cause=name, exact_group=label, pairs=selected.sum(),
                                 parents=len(set(s["pid"][selected])),
                                 min_last_sample_after_effect_ms=lag.min() if len(lag) else None,
                                 **{k: int(v[selected].sum()) for k, v in result.items() if k != "effective_tick"}))
    check(sum(r["pairs"] for r in rows if r["exact_group"] == "all") == int(s["exact"].sum()),
          "lost strict matches")
    summary = save("precision_overlap", rows)
    record(WORK/"history_check.done", dict(summary=summary, code=plant.digest(Path(__file__)),
                                           exit=0, hardware=False))
    print("Checked 16,384 simulated histories; no last-ten observation precedes the effective command.")


if __name__ == "__main__":
    main()
