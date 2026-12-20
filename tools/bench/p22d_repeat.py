"""Offline export of unloaded repeat sessions. Never control the real device."""
import argparse
import hashlib
import json
from pathlib import Path

from tools.bench.p22_dynamics import metrics, paired_legs, records, require, trial_rows, write


SPEEDS = [70, 50, 40, 50, 40, 70, 40, 70, 50, 70, 40, 50]
VARIED = [30, 45, 60, 45, 30, 60]
TYPES = ["reset"] + ["out", "return"]*12 + ["sweep", "paired", "amplitude"]


def index_traces(folder):
    traces, pre_only = {}, []
    for path in sorted(folder.glob("*/*.json")):
        item = json.loads(path.read_bytes())
        events = item.get("events", [])
        if not events:
            continue
        if not any(e[0] == "target_request" for e in events):
            require(all(e[0] == "pre" for e in events), "unexpected event in pre-check")
            pre_only.append(dict(file=path.relative_to(folder).as_posix(), n=len(events)))
            continue
        i = item["index"]
        require(0 <= i < 84 and i not in traces and item["run"] == 1+i//28 and
                item["order"] == i % 28 and item["kind"] == TYPES[i % 28], "trial keys")
        traces[i] = item
    return traces, pre_only


def export(folder, destination):
    lines = (folder/"raw.log").read_bytes().splitlines(keepends=True)
    require(lines and lines[-1].endswith(b"\n"), "truncated capture")
    data = list(records(lines, "can1", 104))
    starts, pending, tx = [], True, 0
    for i, d in enumerate(data):
        require(d["kind"] in ("status", "other_tx", "disable_tx", "disable_reply")
                and not d.get("clock_reversed") and not d.get("break_50hz"), "capture issues")
        if d["kind"] == "other_tx":
            require(d["can_id"] == "00000668", "unexpected command")
            if pending:
                starts.append(i)
                pending = False
        elif d["kind"] == "disable_tx":
            require(not pending, "extra disable")
            pending = True
        tx += int(d["direction"] == "T")
    traces, unused = index_traces(folder)
    require(pending and sorted(traces) == list(range(len(starts))), "unmatched capture")
    require(len(starts) == sum(d["kind"] == "disable_reply" for d in data), "reply count")
    all_trials, all_legs, samples, cutoffs = [], [], [], []
    out = {}
    for i, start in enumerate(starts):
        info = traces[i]
        kind, run, order = info["kind"], info["run"], info["order"]
        trial = trial_rows(data, start, info, i+1, kind)
        row = dict(run=run, order=order, **metrics(trial, info))
        row["completed"] = bool(info["ack"] and info["guard_exit"] == 0 and info["post_status_ok"]
                                and info["sent"] and info["reason"] == "end" and row["settled_tail"])
        all_trials.append(row)
        if kind in ("out", "return"):
            setting = SPEEDS[order//2] if kind == "out" else 70
            require(row["initial_setting_erpm"] == setting and row["last_goal_deg"] ==
                    (6 if kind == "out" else 5), "short move mismatch")
            observed = [r for r in trial if r["phase"] == "response" and r["from_request_ms"] <= 200]
            require(observed, "empty 200 ms window")
            last = observed[-1]
            cutoffs.append(dict(run=run, trial=i+1, group=kind, setting_erpm=setting, n=len(observed),
                                at_ms=last["from_request_ms"], position_deg=last["position_feedback_deg"],
                                speed_erpm=last["speed_erpm"], iq_A=last["iq_A"]))
        if kind in ("paired", "amplitude") and row["completed"]:
            intended = ([(q, s) for s in SPEEDS for q in [28.9, 34.9]] if kind == "paired" else
                        [(q, 50) for a in VARIED for q in [(349-a)/10, 34.9]])
            require(len(info["legs"]) == len(intended), "lost direction")
            for d in paired_legs(trial, info, intended):
                all_legs.append(dict(run=run, trial=i+1, group=kind,
                                     nominal_span_deg=6 if kind == "paired" else VARIED[d["pair"]-1]/10,
                                     **d))
        if kind == "sweep" and row["completed"]:
            require(row["last_goal_deg"] == 35 and row["max_deg"] >= 34.8, "sweep endpoint")
        left = start-next(k for k, v in enumerate(info["events"]) if v[0] == "target_request")
        samples.extend(dict(run=run, order=order, **r) for r in trial)
        out.setdefault(run, []).extend(lines[left:left+len(trial)])
    require(tx == sum(r["direction"] == "T" for r in samples), "TX count")
    destination.mkdir(parents=True, exist_ok=False)
    rollup = dict(raw_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), total_lines=len(lines),
                  tx=tx, rx=len(lines)-tx, matched=len(samples), pre_only=unused, rounds=[])
    for run, events in sorted(out.items()):
        where = destination/f"round_{run}"
        where.mkdir()
        measured = [row for row in all_trials if row["run"] == run]
        for name, table in (("trials", measured), ("events", samples), ("legs", all_legs),
                            ("cutoffs_200ms", cutoffs)):
            rows = [r for r in table if r["run"] == run]
            if rows:
                write(where/f"{name}.csv", rows)
        raw = b"".join(events)
        (where/"windows.log").write_bytes(raw)
        rollup["rounds"].append(dict(run=run, windows=len(measured),
            completed=sum(row["completed"] for row in measured), events=len(events),
            positions=sum(row["targets"] for row in measured),
            first_stamp_ns=next(r["kernel_ns"] for r in samples if r["run"] == run),
            last_stamp_ns=next(r["kernel_ns"] for r in reversed(samples) if r["run"] == run),
            windows_sha256=hashlib.sha256(raw).hexdigest()))
    write(destination/"trials.csv", all_trials)
    if all_legs:
        write(destination/"legs.csv", all_legs)
    if cutoffs:
        write(destination/"cutoffs_200ms.csv", cutoffs)
    (destination/"audit.json").write_text(json.dumps(rollup, indent=2)+"\n", encoding="ascii")
    return rollup


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    print(export(args.capture, args.destination))
