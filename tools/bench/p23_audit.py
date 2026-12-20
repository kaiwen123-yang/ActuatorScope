"""Offline AK60 P23. Keep a local log separate from the controller clock. No hardware access."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from collections import Counter

import numpy as np

from tools.bench.p22_events import records
from tools.bench.p22_dynamics import trace_row, require, write
from tools.bench.p23_signal import BINS, K, position, unwrap_step


def phase_witness(events, kind):
    """Find one integer start consistent with all target bytes, using commands alone."""
    first = next(i for i, e in enumerate(events) if e[0] == "target_request")
    req0 = events[first][1]
    lo, hi = 0, req0-events[first-1][1]
    require(0 < hi <= 10_000_000, "unbounded request bracket")
    samples = []
    for i, e in enumerate(events):
        if e[0] == "target_request":
            q, = struct.unpack(">i", bytes.fromhex(e[2])[8:12])
            samples.append((events[i-1][1]-req0, q))

    def quant(delta, off):
        return round(position(kind, max(0, delta+off)/1e9)*10000)

    # Intersect monotone portions of the narrow timing bracket to get a candidate.
    # Only exact forward replay of ALL values accepts it.
    for delta, q in samples:
        low = quant(delta, lo)
        high = quant(delta, hi)
        if low == high:
            continue
        sign = 1 if high > low else -1
        if not sign*low <= sign*q <= sign*high:
            continue
        if low != q:
            left, right = lo, hi
            while left < right:
                mid = (left+right)//2
                if sign*quant(delta, mid) >= sign*q:
                    right = mid
                else:
                    left = mid+1
            lo = left
        if high != q:
            left, right = lo, hi
            while left < right:
                mid = (left+right+1)//2
                if sign*quant(delta, mid) <= sign*q:
                    left = mid
                else:
                    right = mid-1
            hi = left
    witness = (lo+hi)//2
    require(all(quant(d, witness) == x for d, x in samples), "waveform not reproducible")
    return witness


def align_window(raw, start, trial, repeat):
    ev = trial["events"]
    n = next(i for i, a in enumerate(ev) if a[0] == "target_request")
    segment = raw[start-n:start-n+len(ev)]
    require(len(segment) == len(ev) and start >= n, "incomplete trace")
    t0 = segment[n]["stamp_ns"]
    req0 = ev[n][1]
    # The waveform clock started after the final precheck read and before the
    # first request, including bookkeeping. Do not identify it with either stamp.
    bracket = (req0-ev[n-1][1])/1e9
    require(0 < bracket <= .010, "unbounded request bracket")
    kind = trial["kind"]
    rows = []
    raw_count = None
    accumulated = None
    last = None
    goal, setting = None, None
    index = 0
    for i, (e, r) in enumerate(zip(ev, segment)):
        stage, t, data = e
        require((r["direction"], r["can_id"], r["data"]) == trace_row(e), f"event mismatch {i}")
        require(last is None or t > last, "monotonic clock")
        last = t
        sign = trial["sign"]
        if stage == "target_request":
            index += 1
            if kind == "turn":
                require(r["can_id"] == "00000368", "velocity")
                setting, = struct.unpack(">i", bytes.fromhex(r["data"]))
                require(0 < setting*sign <= 70, "unexpected velocity")
            else:
                require(r["can_id"] == "00000668", "position")
                target, speed, acc = struct.unpack(">ihh", bytes.fromhex(r["data"]))
                goal, setting = target/10000, speed*10
                require((speed, acc) == (7, 28), "profile setting")
        elif stage == "disable_request":
            require(r["kind"] == "disable_tx", "not a disable")
        turn = None
        unwrapped = None
        if r["direction"] == "R":
            q = round(r["position_29"]*10)
            if raw_count is None:
                accumulated, turn = q, 0
            else:
                step, turn = unwrap_step(raw_count, q)
                accumulated += step
            raw_count = q
            unwrapped = accumulated/10
        rows.append(dict(kind=kind, repetition=repeat, direction=sign, phase=stage, line=r["line"],
                         stamp_ns=r["stamp_ns"], from_tx_s=(r["stamp_ns"]-t0)/1e9, mono_ns=t,
                         from_req_s=(t-req0)/1e9, rx_tx=r["direction"], can_id=r["can_id"],
                         data=r["data"], event=r["kind"], index=index, target_deg=goal,
                         setting_erpm=setting, raw_deg=r.get("position_29"), unwrapped_deg=unwrapped,
                         wrap_sign=turn, speed_erpm=r.get("speed_erpm"), iq_A=r.get("iq_feedback"),
                         temp_C=r.get("board_temp"), flag=r.get("status_byte"), reply_ms=r.get("reply_ms")))
    return rows


def crossings(rows):
    """Count 360 degree boundaries in the recorded coordinate. Never infer a wrap from a crossing."""
    first = next(r for r in rows if r["phase"] == "target_request")
    sign = first["direction"]
    prev = [r for r in rows if r["phase"] == "pre"][-1]
    hits, seen = [], set()
    for r in rows:
        if r["phase"] != "response":
            continue
        a, b = prev["unwrapped_deg"], r["unwrapped_deg"]
        if sign > 0:
            level = 360*(math.floor(a/360)+1)
        else:
            level = 360*(math.ceil(a/360)-1)
        if (b-level)*sign >= 0 and level not in seen:
            hits.append(dict(repetition=r["repetition"], direction=sign, threshold_deg=level,
                             at_s=r["from_tx_s"], previous_deg=prev["raw_deg"], current_deg=r["raw_deg"],
                             previous_erpm=prev["speed_erpm"], current_erpm=r["speed_erpm"],
                             gap_ms=(r["stamp_ns"]-prev["stamp_ns"])/1e6, wrap_sign=r["wrap_sign"],
                             raw_line=r["line"]))
            seen.add(level)
        prev = r
    return hits


def summarize(trial, rows):
    commands = [r for r in rows if r["phase"] == "target_request"]
    feedback = [r for r in rows if r["phase"] == "response"]
    stopped = [r for r in rows if r["phase"] == "after"]
    pre = [r for r in rows if r["phase"] == "pre"]
    replies = [r for r in rows if r["event"] == "disable_reply"]
    stop = [r for r in rows if r["phase"] == "disable_request"]
    require(len(stop) == len(replies) == 1 and len(commands) == trial["targets"], "TX or reply count")
    require(len(stopped) >= 15 and len(feedback) > 5, "trace length")
    tail = stopped[-15:]
    settled = (all(r["speed_erpm"] == r["iq_A"] == r["flag"] == 0 for r in tail) and
               len({r["raw_deg"] for r in tail}) == 1)
    t = np.array([r["from_tx_s"] for r in feedback])
    q = np.array([r["unwrapped_deg"] for r in feedback])
    v = np.array([r["speed_erpm"] for r in feedback])
    iq = np.array([r["iq_A"] for r in feedback])
    x = np.array([r["from_tx_s"] for r in commands])
    gap = np.diff(x)*1000
    step = np.diff(t)*1000
    start = pre[-1]["raw_deg"]
    kind = trial["kind"]
    count = trial["sign"]
    motion = kind == "turn"
    level = np.array([r["target_deg"] for r in feedback]) if not motion else None
    spin = q[-1]-start
    hit = crossings(rows) if motion else []
    ok = (trial["ack"] and trial["guard"] == 0 and trial["reason"] == "end"
          and "error" not in trial and trial["tail_static"] and settled)
    witness = None if motion else phase_witness(trial["events"],kind)
    return dict(kind=kind, repetition=rows[0]["repetition"], direction=count, completed=ok,
                consistent_start_before_request_ns=witness,
                seconds=stop[0]["from_tx_s"], command_count=len(commands), response_count=len(t),
                start_deg=start, q_min_deg=q.min(), q_max_deg=q.max(), end_feedback_deg=feedback[-1]["raw_deg"],
                end_unwrapped_deg=q[-1], after_deg=tail[-1]["raw_deg"], travel_deg=spin,
                rev=spin/360 if motion else None,
                crossings=len(hit) if motion else None, raw_wraps=sum(r["wrap_sign"] != 0 for r in feedback),
                v_abs_max_erpm=abs(v).max(), iq_abs_max_A=abs(iq).max(), temp_max_C=max(r["temp_C"] for r in feedback),
                disable_reply_ms=replies[0]["reply_ms"], rx_p50_ms=np.median(step), rx_max_ms=step.max(),
                tx_p50_ms=np.median(gap) if gap.size else None, tx_max_ms=gap.max() if gap.size else None,
                raw_largest_increment_deg=np.max(abs(np.diff([r["raw_deg"] for r in feedback]))),
                unwrapped_largest_increment_deg=np.max(abs(np.diff(q))),
                backwards_ticks=int((count*np.diff(q) < 0).sum()) if motion else None,
                mean_rate_deg_s=spin/(t[-1]-t[0]) if motion else None,
                feedback_rms_deg=float(np.sqrt(np.mean((q-level)**2))) if not motion else None,
                integral_deg=float(np.sum(np.diff(t)*(v[1:]+v[:-1]))*3/84)), hit


def frequency_rows(rows):
    # Fit all seven tones jointly over the last 2 full periods before fade-out.
    # Evaluate the held command and output at identical RX log times.
    stable = [r for r in rows if r["phase"] == "response" and 12 <= r["from_tx_s"] < 32]
    t = np.array([r["from_tx_s"] for r in stable])
    require(len(t) >= 990 and np.max(np.diff(t)) < .035, "incomplete central periods")
    omega = 2*np.pi*t[:, None]*np.array(BINS)
    X = np.column_stack([np.ones(len(t)), t-t.mean(), np.sin(omega), np.cos(omega)])
    Y = np.array([(r["target_deg"], r["raw_deg"], r["speed_erpm"], r["iq_A"]) for r in stable])
    model = np.linalg.lstsq(X, Y, rcond=None)[0]
    coeff = model[2:2+len(BINS)] + 1j*model[2+len(BINS):]
    error = np.sqrt(np.mean((X@model-Y)**2, axis=0))
    out = []
    for freq, (command, value, speed, current) in zip(BINS, coeff):
        require(abs(command) > .025, "unexcited tone")
        out.append(dict(repetition=rows[0]["repetition"], frequency_Hz=freq, n=len(t),
                        target_amp_deg=abs(command), feedback_amp_deg=abs(value),
                        gain=abs(value/command), phase_deg=np.angle(value/command, deg=True),
                        speed_amp_erpm=abs(speed), iq_amp_A=abs(current),
                        residual_rms_deg=error[1], below_one_position_count=abs(value)<.1))
    return out


def chirp_rows(rows):
    """Local tracking diagnostic. Three overlapping cycles of a time-varying reference."""
    keep = [r for r in rows if r["phase"] == "response" and 2 <= r["from_tx_s"] < 52]
    t = np.asarray([r["from_tx_s"]-2 for r in keep])
    Y = np.asarray([(r["target_deg"], r["raw_deg"]) for r in keep])
    frequency = .1*np.exp(K*t)
    cycles = (frequency-.1)/K
    out = []
    for center in (.2, .3, .4, .6, .8, 1., 1.2, 1.4, 1.6, 1.8):
        local = cycles-(center-.1)/K
        use = abs(local) < 1.5
        require(use.sum() >= 70 and np.max(np.diff(t[use])) < .035, "chirp gap")
        dt = local[use]
        weight = np.cos(np.pi*dt/3)[:, None]
        X = np.column_stack([np.ones(len(dt)), dt, np.sin(2*np.pi*dt), np.cos(2*np.pi*dt)])
        coef = np.linalg.lstsq(weight*X, weight*Y[use], rcond=None)[0]
        cmd, pos = coef[2]+1j*coef[3]
        require(abs(cmd) > .05, "tiny fitted excitation")
        out.append(dict(repetition=rows[0]["repetition"], center_Hz=center, n=int(use.sum()),
                        low_Hz=frequency[use].min(), high_Hz=frequency[use].max(),
                        target_amp_deg=abs(cmd), feedback_amp_deg=abs(pos),
                        relative_amplitude=abs(pos/cmd), phase_deg=np.angle(pos/cmd,deg=True)))
    return out


def read_files(folder):
    expected = {}
    for line in (folder/"raw.sums").read_text().splitlines():
        value, key = line.split()
        require(key not in expected and key in {"log", "jsonl", "end", "err"}, "invalid receipt")
        expected[key] = value
    require(len(expected) == 4, "receipt entries")
    for key, value in expected.items():
        require(hashlib.sha256((folder/f"raw.{key}").read_bytes()).hexdigest() == value, "hash: "+key)
    require(not (folder/"raw.err").read_bytes(), "candump stderr")
    lines = (folder/"raw.log").read_bytes().splitlines()
    data = list(records(lines, "can1", 104))
    traces = [json.loads(line) for line in (folder/"raw.jsonl").read_text().splitlines()]
    return expected, data, traces, json.loads((folder/"raw.end").read_text())


def evaluate(folder, destination):
    hashes, data, traces, end = read_files(folder)
    counts = Counter(r["kind"] for r in data)
    require(all(r["kind"] in ("status", "other_tx", "disable_tx", "disable_reply")
                and not r.get("clock_reversed") and not r.get("break_50hz") for r in data), "bus issues")
    starts = []
    next_trial = True
    for i, r in enumerate(data):
        if r["kind"] == "other_tx" and next_trial:
            starts.append(i)
            next_trial = False
        if r["kind"] == "disable_tx":
            require(not next_trial, "extra stop")
            next_trial = True
    used = Counter()
    shots, events, edges, spectrum, chirps = [], [], [], [], []
    actual = [a for a in traces if any(e[0]=="target_request" for e in a["events"])]
    require(len(actual) == len(starts) and next_trial, "missing controller trace")
    for start, trial in zip(starts, actual):
        used[trial["kind"]] += 1
        aligned = align_window(data, start, trial, used[trial["kind"]])
        shot, hits = summarize(trial, aligned)
        shots.append(shot)
        edges.extend(hits)
        events.extend(aligned)
        if shot["kind"] == "multisine" and shot["completed"]:
            spectrum.extend(frequency_rows(aligned))
        if shot["kind"] == "chirp" and shot["completed"]:
            chirps.extend(chirp_rows(aligned))
    require(sum(r["rx_tx"] == "T" for r in events) == counts["other_tx"]+counts["disable_tx"], "unmatched TX")
    require(len(shots) == counts["disable_tx"] == counts["disable_reply"], "disable mismatch")
    receipt = dict(sha256=hashes, rows=len(data), counts=counts, controller_records=len(traces),
                   matched=len(events), **end)
    destination.mkdir(parents=True, exist_ok=False)
    for name, values in (("events",events), ("windows", shots), ("boundaries", edges),
                         ("tones", spectrum), ("chirp", chirps)):
        if values:
            write(destination/(name+".csv"), values)
    (destination/"audit.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="ascii")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(evaluate(args.source, args.destination))
