"""Offline AK60-6 V3.0 KV80 intake. No device access or control path.

python -B -m tools.bench.p20_intake init [name]
python -B -m tools.bench.p20_intake check [name] [--save]
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from tools.bench import replay


BASE = replay.ROOT / "local" / "p20"
META = dict(schema="AS-P20-1", model="AK60-6 V3.0 KV80", origin="unknown", scope="unknown",
            outcome="not_run", stop_reason="NA", device_id="NA", config_id="NA", board="NA",
            firmware="NA", recorder="NA", mode="NA", position_side="NA",
            can_node="NA", order_2a="NA", t_available_basis="NA", rx_clock_id="NA", t_rx_unit="NA")
MANUAL = ("elapsed_s", "bus_V", "bus_A", "position_deg", "speed_ERPM", "iq_A",
          "board_degC", "motor_degC", "fault_code")
RX = ("direction", "extended", "frame_type", "frame_id", "dlc", "payload_hex",
      "t_rx", "t_available", "buffer_overrun", "clock_id")


class Invalid(ValueError):
    """Only fixed messages may reach the console. Records can contain private identifiers."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def folder_for(name):
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name)
            and not re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", name, re.I),
            "invalid session name")
    folder = BASE / name
    require(folder.resolve() == folder.absolute(), "linked session directory")
    return folder


def init(folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "originals").mkdir()
    (folder / "session.json").write_text(json.dumps(META, indent=2) + "\n", encoding="utf-8")
    for file, fields in (("manual.csv", MANUAL), ("rx.csv", RX)):
        (folder / file).write_text(",".join(fields) + "\n", encoding="utf-8")


def unique_object(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def metadata(text):
    m = json.loads(text, object_pairs_hook=unique_object)
    require(isinstance(m, dict) and m.keys() == META.keys(), "session.json fields")
    for k, v in m.items():
        if k == "can_node" and type(v) is int and 0 <= v <= 255:
            continue
        require(isinstance(v, str) and v and v.strip() == v, "invalid session field: " + k)
        if k == "can_node":
            require(v == "NA", "can_node must be integer or NA")
    require(m["schema"] == META["schema"] and m["model"] == META["model"], "schema or model")
    for key, allowed in dict(origin=("unknown", "synthetic", "hardware"),
                             scope=("unknown", "static", "dynamic"),
                             outcome=("not_run", "unknown", "aborted", "complete"),
                             mode=("NA", "servo", "MIT", "other"),
                             position_side=("NA", "rotor", "output"),
                             order_2a=("NA", "big", "little"),
                             t_available_basis=("NA", "host_monotonic_s"),
                             t_rx_unit=("NA", "s")).items():
        require(m[key] in allowed, "invalid session field: " + key)
    require((m["outcome"] == "aborted") == (m["stop_reason"] != "NA"), "aborted needs stop_reason")
    return m


def rows(text, fields, name):
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    require(reader.fieldnames == list(fields), name + " header or units")
    for row in reader:
        require(None not in row and all(v and v.strip() == v for v in row.values()),
                f"{name} line {reader.line_num}: blank or extra field")
        yield row


def number(value, field):
    try:
        x = float(value)
    except ValueError:
        raise Invalid("invalid number: " + field) from None
    require(math.isfinite(x), "nonfinite: " + field)
    return x


def ranges(records, fields):
    result = {}
    for key, unit in fields.items():
        values = [r[key] for r in records if key in r]
        if values:
            result[unit] = dict(n=len(values), min=min(values), max=max(values))
    return result


def manual_summary(data, issues):
    samples, times = [], []
    for r in rows(data, MANUAL, "manual.csv"):
        t = number(r["elapsed_s"], "elapsed_s")
        require(t >= 0 and (not times or t > times[-1]), "duplicate or reversed manual time")
        times.append(t)
        sample = {k: number(r[k], k) for k in MANUAL[1:] if r[k] != "NA"}
        require(sample, "empty manual observation")
        if "fault_code" in sample:
            require(re.fullmatch("[0-9]+", r["fault_code"]) and sample["fault_code"] <= 255,
                    "fault_code must be uint8 or NA")
        samples.append(sample)
    faults = [s["fault_code"] for s in samples if "fault_code" in s]
    if times:
        if len(times) < 2:
            issues.append("manual_single_observation")
        if len(faults) < len(times):
            issues.append("manual_fault_status_missing")
        if any(faults):
            issues.append("manual_fault_reported")
        if not any(set(s) - {"fault_code"} for s in samples):
            issues.append("manual_status_only")
    return dict(observations=len(times), span_s=times[-1]-times[0] if times else None,
                fault_observations=sum(bool(f) for f in faults), fault_known=len(faults),
                ranges=ranges(samples, {k: k for k in MANUAL[1:-1]}))


def can_summary(data, m, issues):
    records = list(rows(data, RX, "rx.csv"))
    if not records:
        return None
    require(m["mode"] == "servo" and m["can_node"] != "NA", "servo mode and node required")
    require(m["t_available_basis"] == "host_monotonic_s", "unknown CAN availability clock")
    last_available = last_rx = -math.inf
    last_counter = 0
    by_kind = {}
    for r in records:
        require(r["clock_id"] == m["rx_clock_id"], "mixed RX clock domains")
        t = number(r["t_available"], "t_available")
        require(t >= last_available, "reversed t_available")
        last_available = t
        rx = None
        if r["t_rx"] != "NA":
            require(m["t_rx_unit"] == "s" and r["clock_id"] != "NA", "unknown RX clock or unit")
            rx = number(r["t_rx"], "t_rx")
            require(rx >= last_rx, "reversed t_rx")
            last_rx = rx
        if r["buffer_overrun"] != "NA":
            counter = int(r["buffer_overrun"])
            require(counter >= last_counter, "invalid or reset overrun counter")
            last_counter = counter
        # Equal angles are legitimate. Identical time keys within a channel are ambiguous.
        kind = int(r["frame_id"], 0)
        prev_t, prev_rx = by_kind.get(kind, (-math.inf, -math.inf))
        require(t > prev_t and (rx is None or rx > prev_rx), "duplicate CAN time key")
        by_kind[kind] = t, prev_rx if rx is None else rx
    events, rejected = replay.history(records, m["can_node"], last_available, m["order_2a"])
    require(not rejected and len(events) == len(records), "invalid CAN feedback, identity or byte order")
    stats = {k: replay.summary(events, k) for k in ("position_29", "position_2a")}
    if stats["position_29"]["frames"] < 2:
        issues.append("insufficient_0x29_feedback")
    if stats["position_29"]["fault_frames"]:
        issues.append("can_fault_reported")
    if last_counter:
        issues.append("overrun_counter_nonzero")
    measured = ranges(events, dict(position_29="position_29_deg", speed_erpm="speed_ERPM",
                                   iq_feedback="iq_A", board_temp="board_degC",
                                   position_2a="position_2a_deg"))
    if m["scope"] == "dynamic":
        pos = measured.get("position_29_deg")
        if not pos or pos["min"] == pos["max"]:
            issues.append("no_0x29_position_change")
    return dict(arrivals=stats, ranges=measured, rx_known=sum(e["t_rx"] is not None for e in events),
                overrun_known=sum(e["buffer_overrun"] is not None for e in events))


def assess(meta_text, manual_text, rx_text):
    m = metadata(meta_text)
    issues = []
    manual = manual_summary(manual_text, issues)
    can = can_summary(rx_text, m, issues)
    observed = bool(manual["observations"] or can)
    require(not (m["outcome"] == "not_run" and observed), "not_run conflicts with observations")
    require(not (m["scope"] == "dynamic" and manual["observations"]), "manual observations are static only")
    if not observed:
        issues.append("no_observations")
    if m["outcome"] != "complete":
        issues.append(m["outcome"])
    for k in ("origin", "scope", "device_id", "config_id", "board", "firmware", "recorder",
              "mode", "position_side"):
        if m[k].lower() in ("na", "unknown"):
            issues.append("unknown_" + k)
    return dict(schema=META["schema"], origin=m["origin"], declared_scope=m["scope"],
                outcome=m["outcome"], quality="review" if issues else "record_only", issues=issues,
                manual_static=manual, can_rx=can, position_side=m["position_side"],
                device_sample_time=None, independent_load_angle=None, independent_shaft_torque=None)


def inspect_session(folder, save=False):
    """Hash the exact text inputs used, plus unparsed original files. Never replace an archive."""
    originals = folder / "originals"
    require(originals.resolve() == originals.absolute(), "linked originals")
    hashes, inputs = {}, []
    for name in ("session.json", "manual.csv", "rx.csv"):
        path = folder / name
        require(path.is_file() and not path.is_symlink(), "missing or linked input: " + name)
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        inputs.append(raw.decode("utf-8-sig"))
    result = assess(*inputs)
    for path in sorted(originals.iterdir()):
        require(path.is_file() and not path.is_symlink(), "originals accepts regular files only")
        with path.open("rb") as f:
            hashes["originals/" + path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    result["original_files"] = len(hashes) - len(inputs)
    archive = folder / "archive.json"
    require(not archive.is_symlink(), "linked archive")
    if archive.exists():
        previous = json.loads(archive.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        require(isinstance(previous, dict) and previous.get("sha256") == hashes,
                "inputs changed since archive")
        require(previous.get("summary") == result, "summary changed since archive")
        result["archive"] = "matched"
    elif save:
        require(result["outcome"] != "not_run", "cannot archive a blank template")
        data = json.dumps(dict(sha256=hashes, summary=result), indent=2, allow_nan=False)
        with archive.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
        result["archive"] = "created"
    else:
        result["archive"] = "absent"
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("init", "check"):
        command = sub.add_parser(action)
        command.add_argument("name", nargs="?", default="intake", help="session under local/p20/")
        if action == "check":
            command.add_argument("--save", action="store_true", help="save one local manifest and summary")
    args = p.parse_args(argv)
    try:
        folder = folder_for(args.name)
        if args.action == "init":
            init(folder)
            print("Template created under local/p20/" + args.name)
            return 0
        result = inspect_session(folder, args.save)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(result["quality"] != "record_only")
    except FileExistsError:
        reason = "already exists, no overwrite"
    except Invalid as error:
        reason = str(error)
    except (ValueError, OSError, csv.Error, OverflowError):
        reason = "check file access, UTF-8, JSON, CSV and numeric fields"
    print(json.dumps(dict(quality="invalid", reason=reason)))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
