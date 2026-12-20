"""Index a candump -L -x file, including recorded TX. No device or socket access."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter, deque
from pathlib import Path

from tools.bench.p22_static import DATA, LINE
from tools.bench.replay import decode


def records(lines, iface, node):
    """Preserve all CAN frames in the raw file. The index selects one classic node."""
    last = prev_status = prev_q = disable = origin = None
    for num, raw in enumerate(lines, 1):
        match = LINE.fullmatch(raw.decode("ascii", errors="replace").strip())
        if not match:
            yield dict(line=num, kind="unparsed")
            prev_q = disable = prev_status = None
            continue
        sec, frac, dev, key, body, direction = match.groups()
        ns = int(sec)*10**9 + int(frac.ljust(9, "0"))
        if origin is None:
            origin = ns
        row = dict(line=num, stamp_ns=ns, elapsed_ms=(ns-origin)/1e6,
                   can_id=key, data=body, direction=direction)
        fid = int(key, 16)
        if last is not None and ns < last:
            prev_q = disable = prev_status = None
            row["clock_reversed"] = 1
        last = ns
        if (dev != iface or len(key) != 8 or fid > 0x1fffffff or fid & 255 != node
                or not DATA.fullmatch(body) or direction not in ("R", "T")):
            yield dict(**row, kind="other")
            disable = prev_q = prev_status = None
            continue
        fn = fid >> 8
        if direction == "T":
            is_disable = fn == 15 and not body
            disable = ns if is_disable else None
            yield dict(**row, kind="disable_tx" if is_disable else "other_tx")
            continue
        if fn != 0x29:
            yield dict(**row, kind="other_rx")
            disable = prev_q = prev_status = None
            continue
        try:
            data = decode(dict(direction="RX", frame_type="DATA", extended=1,
                               frame_id=hex(fid), payload_hex=body, dlc=len(body)//2), node)
        except ValueError:
            yield dict(**row, kind="bad_status")
            disable = prev_q = prev_status = None
            continue
        flag = data.pop("fault_code")
        elapsed = None if disable is None else ns-disable
        # Interpret 0x77 only on the first status after a matching local disable.
        if flag == 0x77 and elapsed is not None and 0 <= elapsed <= 50_000_000:
            kind = "disable_reply"
            row["reply_ms"] = elapsed/1e6
        elif flag:
            kind = "nonzero_status"
        else:
            kind = "status"
        disable = None
        if prev_status is not None:
            gap = ns-prev_status
            row["interval_ms"] = gap/1e6
            if not 0 < gap <= 50_000_000:
                prev_q = None
                row["break_50hz"] = 1
        q = data["position_29"]
        row["position_changed"] = int(prev_q is not None and q != prev_q)
        row["speed_nonzero"] = int(data["speed_erpm"] != 0)
        row["iq_nonzero"] = int(data["iq_feedback"] != 0)
        prev_q, prev_status = q, ns
        yield dict(**row, **data, status_byte=flag, kind=kind)


COLUMNS = ("line stamp_ns elapsed_ms interval_ms direction can_id data kind position_29 "
           "speed_erpm iq_feedback board_temp status_byte reply_ms position_changed "
           "speed_nonzero iq_nonzero clock_reversed break_50hz").split()


def export(src, dst, iface, node, follow=False):
    """Write a new directory. Follow mode is finite and stops on the recorder exit file."""
    dst.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    digest = hashlib.sha256()
    deadline = time.monotonic()+1900

    def lines(f):
        while True:
            offset = f.tell()
            line = f.readline()
            if line.endswith(b"\n"):
                digest.update(line)
                yield line
            elif follow and not (src.parent/"exit.txt").exists() and time.monotonic() < deadline:
                f.seek(offset)
                time.sleep(.1)
            else:
                if line:
                    counts["partial_tail"] += 1
                return

    with src.open("rb") as f, (dst/"events.csv").open("x", encoding="ascii", newline="") as g:
        writer = csv.DictWriter(g, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        before = deque(maxlen=25)
        remaining = 0
        for row in records(lines(f), iface, node):
            counts[row["kind"]] += 1
            for name in COLUMNS[-5:]:
                counts[name] += row.get(name, 0)
            if row.get("speed_nonzero") or row.get("position_changed"):
                counts["kinematic_rows"] += 1
            if row["kind"] != "status" or any(row.get(k) for k in COLUMNS[-5:]):
                writer.writerows(before)
                before.clear()
                remaining = 26
            if remaining:
                writer.writerow(row)
                remaining -= 1
                g.flush()
            else:
                before.append(row)
    summary = dict(counts=counts, sha256_complete_lines=digest.hexdigest(), node=node, iface=iface,
                   source=src.name, recorder_exit_present=(src.parent/"exit.txt").exists())
    (dst/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="ascii")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("new_directory", type=Path)
    parser.add_argument("--node", type=int, required=True, choices=range(256), metavar="0..255")
    parser.add_argument("--iface", required=True)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export(args.log, args.new_directory, args.iface, args.node, args.follow)))
