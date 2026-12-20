"""Offline AK60 P22D audit. Match recorded CAN traffic to local program traces in order."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from tools.bench.p22_events import records


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_capture(folder):
    raw = (folder/"raw.log").read_bytes()
    require(raw.endswith(b"\n"), "incomplete tail")
    for entry in (folder/"SHA256SUMS").read_text().splitlines():
        expected, name = entry.split()
        require(name == Path(name).name, "name")
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest() == expected, "receipt")
    require(not (folder/"capture.err").read_bytes(), "capture stderr")
    return raw.splitlines()


def join_logs(a, b):
    first = a.index(b[0])
    count = min(len(a)-first, len(b))
    require(a[first:first+count] == b[:count], "overlap")
    return a+b[count:], count


def trace_row(event):
    stage, t, hx = event
    code, size, data = struct.unpack("<IB3x8s", bytes.fromhex(hx))
    require(code & 0xe0000000 == 0x80000000 and size <= 8, "not classic EFF")
    direction = "T" if stage.endswith("_request") else "R"
    return direction, f"{code & 0x1fffffff:08X}", data[:size].hex().upper()


def trial_rows(all_rows, start, info, num, group):
    events = info["events"]
    first = next(i for i, e in enumerate(events) if e[0] == "target_request")
    t0 = events[first][1]
    left = start-first
    actual = all_rows[left:left+len(events)]
    require(left >= 0 and len(actual) == len(events), "truncated trace")
    output = []
    active = 0
    for i, (row, event) in enumerate(zip(actual, events)):
        require((row["direction"], row["can_id"], row["data"]) == trace_row(event),
                f"mismatch trial {num}, index {i}")
        phase, t, _ = event
        if phase == "target_request":
            target, speed, accel = struct.unpack(">ihh", bytes.fromhex(row["data"]))
            active += 1
        out = dict(trial=num, group=group, phase=phase, kernel_ns=row["stamp_ns"],
                   from_tx_ms=(row["stamp_ns"]-all_rows[start]["stamp_ns"])/1e6,
                   mono_ns=t, from_request_ms=(t-t0)/1e6,
                   direction=row["direction"], can_id=row["can_id"], payload_hex=row["data"],
                   kind=row["kind"], command_index=active,
                   last_target_deg=target/1e4 if active else None,
                   last_speed_setting_erpm=speed*10 if active else None,
                   last_acceleration_field=accel if active else None,
                   position_feedback_deg=row.get("position_29"), speed_erpm=row.get("speed_erpm"),
                   iq_A=row.get("iq_feedback"), board_degC=row.get("board_temp"),
                   status_byte=row.get("status_byte"), reply_ms=row.get("reply_ms"))
        output.append(out)
    require(sum(r["kind"] == "disable_reply" for r in output) == 1, "reply count")
    require(sum(r["phase"] == "disable_request" for r in output) == 1, "stop count")
    require(all(a["mono_ns"] < b["mono_ns"] for a, b in zip(output, output[1:])), "time")
    return output


def metrics(rows, info):
    run = [r for r in rows if r["phase"] == "response"]
    pre = [r for r in rows if r["phase"] == "pre"]
    tail = [r for r in rows if r["phase"] == "after"]
    stop = next(r for r in rows if r["phase"] == "disable_request")
    reply = next(r for r in rows if r["kind"] == "disable_reply")
    t = np.array([r["from_tx_ms"] for r in run])
    q = np.array([r["position_feedback_deg"] for r in run])
    v = np.array([r["speed_erpm"] for r in run])
    current = np.array([r["iq_A"] for r in run])
    q0 = pre[-1]["position_feedback_deg"]
    goal = run[-1]["last_target_deg"]
    issued = [r for r in rows if r["phase"] == "target_request"]
    available = t >= issued[-1]["from_tx_ms"]
    def onset(mask):
        return float(t[np.where(mask)[0][0]]) if mask.any() else None
    nonzero = np.where(v != 0)[0]
    return dict(trial=run[0]["trial"], group=run[0]["group"], program_result=info["reason"],
                targets=stop["command_index"], n_rx=len(run),
                initial_setting_erpm=run[0]["last_speed_setting_erpm"], start_deg=q0,
                last_goal_deg=goal, min_deg=q.min(), max_deg=q.max(), before_disable_deg=q[-1],
                tail_deg=tail[-1]["position_feedback_deg"], min_erpm=v.min(), max_erpm=v.max(),
                min_iq_A=current.min(), max_iq_A=current.max(),
                first_nonzero_iq_ms=onset(current != 0), first_nonzero_speed_ms=onset(v != 0),
                first_changed_deg_ms=onset(q != q0), first_goal_ms=onset((q == goal) & available),
                duration_ms=stop["from_tx_ms"], disable_reply_ms=reply["reply_ms"],
                speed_at_reply=reply["speed_erpm"], max_board_degC=max(r["board_degC"] for r in run),
                moving_status=int((v != 0).sum()),
                interior_zero_speed=int((v[nonzero[0]:nonzero[-1]] == 0).sum()) if nonzero.size else None,
                erpm_integral_deg=float(np.sum((v[1:]+v[:-1])*.5*np.diff(t))*.006/84),
                settled_tail=all(r["speed_erpm"] == r["iq_A"] == r["status_byte"] == 0
                                 and r["position_feedback_deg"] == tail[-1]["position_feedback_deg"]
                                 for r in tail[-12:]))


def paired_legs(rows, info, intended=None):
    """Cut the continuous trial at controller turn markers. No interpolation of missing states."""
    segments = []
    starts = [t for _, t in info["legs"]]
    starts.append(next(r["mono_ns"] for r in rows if r["phase"] == "disable_request"))
    for i, (begin, end) in enumerate(zip(starts, starts[1:])):
        block = [r for r in rows if begin <= r["mono_ns"] < end]
        commands = [r for r in block if r["phase"] == "target_request"]
        feedback = [r for r in block if r["phase"] == "response"]
        if not commands or not feedback:
            raise ValueError("incomplete leg")
        start_tx = commands[0]["kernel_ns"]
        start = [r for r in rows if r["mono_ns"] < begin and r["direction"] == "R"][-1]
        speed = commands[0]["last_speed_setting_erpm"]
        goal = commands[-1]["last_target_deg"]
        sign = 1 if i % 2 else -1
        require(all(r["last_speed_setting_erpm"] == speed for r in commands), "mixed settings")
        if intended is None:
            require(goal == (34.9 if sign == 1 else 28.9), "unexpected endpoint")
        else:
            require((goal, speed) == intended[i], "unexpected endpoint or setting")
        t = np.array([(r["kernel_ns"]-start_tx)/1e6 for r in feedback])
        v = np.array([r["speed_erpm"] for r in feedback])
        q = np.array([r["position_feedback_deg"] for r in feedback])
        iq = np.array([r["iq_A"] for r in feedback])
        reached = np.where(sign*(q-goal) >= 0)[0]
        def integral(erpm):
            return float(np.sum(np.diff(t)*(erpm[1:]+erpm[:-1])*.5)*.006/84)
        segments.append(dict(leg=i+1, pair=i//2+1, direction="positive" if sign == 1 else "negative",
                             setting_erpm=speed, first_tx_ns=start_tx, samples=len(feedback),
                             targets=len(commands), start_deg=start["position_feedback_deg"],
                             goal_deg=goal, last_deg=q[-1], measured_change_deg=q[-1]-q[0],
                             integral_deg=integral(v), half_bin_sensitivity_deg=integral(v+5*np.sign(v)),
                             first_crossing_ms=t[reached[0]] if reached.size else None,
                             first_speed_ms=t[np.nonzero(v)[0][0]] if v.any() else None,
                             end_sample_ms=t[-1], peak_abs_erpm=max(abs(v)),
                             peak_abs_iq_A=max(abs(iq)), position_200ms_deg=q[t <= 200][-1],
                             initial_board_degC=start["board_degC"]))
    return segments


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(first, second, dest, third=None):
    lines, overlap = join_logs(read_capture(first), read_capture(second))
    if third is not None:
        lines, extra = join_logs(lines, read_capture(third))
        overlap += extra
    all_rows = list(records(lines, "can1", 104))
    require(all(r["kind"] in ("status", "disable_reply", "disable_tx", "other_tx")
                and not r.get("clock_reversed") and not r.get("break_50hz") for r in all_rows),
            "unaccounted bus event or discontinuity")
    traces = [("first", first/"first-104/trace.json"), ("single_long", second/"series-104/00.json"),
              ("interrupted", second/"repeat-104/00.json")]
    traces.extend(("reset" if n == 0 else "out" if n % 2 else "return",
                   second/f"repeat-104b/{n:02}.json") for n in range(25))
    traces.append(("continuous", second/"sweep-104/00.json"))
    if third is not None and (third/"crossover-104/00.json").is_file():
        path = third/"crossover-104/00.json"
        if "target_request" in [e[0] for e in json.loads(path.read_text())["events"]]:
            traces.append(("paired", path))
    pending = True
    starts = []
    for i, row in enumerate(all_rows):
        if row["kind"] == "other_tx":
            require(row["can_id"] == "00000668", "unexpected tx")
            if pending:
                starts.append(i)
                pending = False
        if row["kind"] == "disable_tx":
            pending = True
    require(len(starts) == len(traces), "unmatched records")
    expanded, summary, legs = [], [], []
    for num, ((group, path), idx) in enumerate(zip(traces, starts), 1):
        rec = json.loads(path.read_text())
        rows = trial_rows(all_rows, idx, rec, num, group)
        expanded.extend(rows)
        summary.append(metrics(rows, rec))
        if group == "paired":
            legs = paired_legs(rows, rec)
    require(sum(r["direction"] == "T" for r in expanded)+1 ==
            sum(r["direction"] == "T" for r in all_rows), "unmatched tx")
    receipt = dict(unique_lines=len(lines), overlapping_lines=overlap,
                   command_count=sum(r["kind"] == "other_tx" for r in all_rows),
                   disable_count=sum(r["kind"] == "disable_tx" for r in all_rows),
                   disable_replies=sum(r["kind"] == "disable_reply" for r in all_rows),
                   rx_count=sum(r["direction"] == "R" for r in all_rows),
                   trials=len(summary), matched_events=len(expanded),
                   complete_sha256=hashlib.sha256(b"\n".join(lines)+b"\n").hexdigest())
    dest.mkdir(parents=True, exist_ok=False)
    write(dest/"events.csv", expanded)
    write(dest/"trials.csv", summary)
    if legs:
        write(dest/"paired_legs.csv", legs)
    (dest/"audit.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="ascii")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("new_directory", type=Path)
    p.add_argument("--third", type=Path)
    args = p.parse_args()
    print(audit(args.first, args.second, args.new_directory, args.third))
