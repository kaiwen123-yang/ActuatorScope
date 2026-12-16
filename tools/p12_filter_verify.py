"""Reconstruct the native reference laws and test the order of torque and motion separation."""
import hashlib
import json

from p12_filter import (BLOCK, CASES, WORK, base, check, design, gates, np,
                        plant, record, signature)
from p12_filter_score import read, save


def first(mask):
    return np.where(mask.any(-1), mask.argmax(-1), mask.shape[-1])


def replay(case, direction, held, begin, receipt):
    ids = np.arange(begin, begin+BLOCK)
    u, p, r, unit, known, scale, rotation = design(ids, direction, "native")
    # Independent check of the received-time law and history construction.
    state, tr = base.history(plant.start(u), p, u, held)
    plans, gains, inputs = [], [], []
    for k, pid in enumerate(ids):
        rng = np.random.default_rng([111216, int(pid), 1])
        sl = slice(k*8, k*8+8)
        rx = plant.receive(tr[sl], u[sl], unit[k], known[k], rng)
        m, g = plant.menus(r[k], 1+pid % 4, rx, scale[k], rotation[k])
        inputs.append(rx)
        plans.append(m)
        gains.append(g)
    live = np.concatenate(inputs)
    command, feedback = np.concatenate(plans), np.concatenate(gains)
    y, _, future = plant.simulate(state, p, command, feedback, trace=True)
    for key, value in (("input_sha", live), ("plan_sha", command), ("labels_sha", y)):
        check(hashlib.sha256(value.tobytes()).hexdigest() == receipt[key], "native replay changed")
    # Use the actual drive demand and bound before every mechanical integration step.
    torque = lambda z: np.clip(z[..., 3], -z[..., 4], z[..., 4])
    effort = torque(future)
    t_effort = first(effort[::2] != effort[1::2])
    t_load = first(y[::2] != y[1::2])
    t_useful = first(abs(effort[::2]-effort[1::2]) > 1e-8)
    over = abs(tr[:, 180:, 3]) > tr[:, 180:, 4]
    # All 60 preload samples are retained. A same-side plateau must have
    # two saturated raw commands and exactly the same applied torque.
    last = torque(tr[:, 180:])
    same_plateau = over[::2] & over[1::2] & (last[::2] == last[1::2])
    return t_effort, t_load, t_useful, same_plateau.any(1)


def main():
    plant.WORK = base.WORK/"free_kernel"
    info = json.loads((WORK/"done_512.json").read_text())
    check(info["code"] == signature() and info["exit"] == 0, "native input signature")
    jobs = {(r["case"], r["version"], r["begin"]): r for r in info["tasks"]}
    clip = base.compile_history()
    rows, paired_settings = [], []
    for case, (direction, constrained) in CASES.items():
        s = read(case, "native", 512, jobs)
        parts = [replay(case, direction, clip if constrained else None, i, jobs[case, "native", i])
                 for i in range(0, 512, BLOCK)]
        ta, tq, tm, plateau = map(np.concatenate, zip(*parts))
        matched = s["exact"] & (s["state"] == 1)
        check(np.all(tq[matched] >= ta[matched]), "motion diverged before applied torque")
        for task in range(1, 5):
            all_task = s["pid"] % 4 == task-1
            tol = np.quantile(abs(s["aa"][all_task]), .95)
            changed = gates.disjoint(gates.winners(s["J"], tol))
            for speed in (5, 12, 10000):
                eligible = all_task & (s["speed"] == speed)
                mask = eligible & matched
                valid = tm[mask][tm[mask] < 200]
                rows.append(dict(case=case, task=task, speed_rad_s=speed, attempts=eligible.sum(),
                                 reference_only=mask.sum(), matched_parents=len(set(s["pid"][mask])),
                                 common_saturation=(mask & plateau).sum(),
                                 non_tie_changes=(mask & changed).sum(),
                                 saturated_non_tie_changes=(mask & plateau & changed).sum(),
                                 branch_pairs=7*mask.sum(), torque_changes=len(valid),
                                 no_force_gap=(tm[mask] == 200).sum(),
                                 median_first_torque_tick=np.median(valid) if len(valid) else None,
                                 early_motion_errors=int((tq[mask] < ta[mask]).sum()),
                                 mean_forced_mrad=s["forced"][mask].mean() if mask.any() else None))
                # Post-hoc partition of the same native cases. The high speed
                # setting still permits a restrictive acceleration limit.
                for accel in (1250, 5000, 100000000):
                    subset = s["accel"] == accel
                    use = subset & mask
                    paired_settings.append(dict(case=case, task=task, speed_rad_s=speed,
                        accel_rad_s2=accel, attempts=(eligible & subset).sum(),
                        exact_pairs=(eligible & subset & s["exact"]).sum(),
                        reference_only=use.sum(), matched_parents=len(set(s["pid"][use])),
                        common_saturation=(use & plateau).sum(), non_tie_changes=(use & changed).sum(),
                        saturated_non_tie_changes=(use & plateau & changed).sum(),
                        mean_pos_gap_mrad=s["position_gap_mrad"][use].mean() if use.any() else None,
                        mean_vel_gap_rad_s=s["velocity_gap_rad_s"][use].mean() if use.any() else None,
                        G0_speed_hit_rate=(s["speed_est"][use] == speed).mean() if use.any() else None,
                        G0_accel_hit_rate=(s["accel_est"][use] == accel).mean() if use.any() else None))
    check(sum(r["attempts"] for r in rows) == 8192, "unaccounted pair")
    for k in ("attempts", "reference_only", "common_saturation", "non_tie_changes", "saturated_non_tie_changes"):
        check(sum(r[k] for r in rows) == sum(r[k] for r in paired_settings), "speed pairing")
    file_sha = save("onset", rows, "")
    settings_sha = save("ramp", paired_settings, "")
    record(WORK/"verified.json", dict(exit=0, native_blocks=64, labels=114688,
                                      sha256=file_sha, ramp_sha=settings_sha, hardware=False))
    print("64/64 native blocks, 114688 label traces, 0 ordering violations")


if __name__ == "__main__":
    main()
