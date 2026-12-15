"""Check ActuatorScope's event log and rebuild its first-day inventory offline."""

import argparse
import csv
import hashlib
import io
import posixpath
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = "b6ace814d321c7d6beb8a0ad39d19b2495cf4efe"
URL = "https://github.com/kaiwen123-yang/ActuatorScope"
OUT = ROOT / "docs/history.md"
DAILY = re.compile(r"logs/daily/\d{4}-\d{2}-\d{2}\.md")
EVENT = r"AS-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
TITLE = re.compile(r"^##[ \t]+(" + EVENT + r")[ \t　]+(.+)$", re.M)
SHA = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args, data=None):
    return subprocess.check_output(
        ["git", "-c", "core.quotepath=false", *args], cwd=ROOT, input=data
    )


def history():
    """Read actual changes, including both versions of each edited daily log."""
    raw = git("log", "--reverse", "--first-parent", "--raw", "--no-abbrev",
              "--no-renames", "--format=%x00%H%x09%s", "HEAD").decode()
    events = {}
    for block in raw.split("\0")[1:]:
        header, *rows = block.splitlines()
        commit, subject = header.split("\t", 1)
        match = re.match(r"(" + EVENT + r")(?=\s|$)", subject)
        require(match, f"{commit[:8]} missing event ID in subject")
        event = match[1]
        require(event not in events, f"duplicate commit ID {event}")
        files = {}
        for row in filter(None, rows):
            fields, path = row.split("\t", 1)
            files[path] = fields.split()[2:4]
        events[event] = (commit, files)
    return events


def blobs(ids):
    """Read only tracked Git objects, checking each against its Git object ID."""
    ids = sorted(set(ids) - {"0" * 40})
    stream = io.BytesIO(git("cat-file", "--batch", data=("\n".join(ids) + "\n").encode()))
    result = {}
    for oid in ids:
        name, kind, size = stream.readline().split()
        content = stream.read(int(size))
        require(name.decode() == oid and kind == b"blob" and stream.read(1) == b"\n",
                f"unexpected Git object {oid}")
        actual = hashlib.sha1(b"blob " + size + b"\0" + content).hexdigest()
        require(actual == oid, f"corrupt object {oid}")
        result[oid] = content
    return result


def sections(path, text):
    matches = list(TITLE.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        yield m[1], (path, text.count("\n", 0, m.start()) + 1,
                     m[2].strip(), set(SHA.findall(text[m.end():end])))


def check_log(events, logs):
    """Only a later event can record an earlier commit's full SHA."""
    missing = set()
    require(events.keys() <= logs.keys(), f"missing headings: {events.keys() - logs.keys()}")
    for event, (commit, _) in events.items():
        missing.difference_update(logs[event][3])
        missing.add(commit)
    missing.discard(commit)  # The tip can only be recorded at a later commit.
    require(not missing, f"missing subsequent log references: {sorted(missing)}")


def snapshot(events):
    tree = {}
    for entry in git("ls-tree", "-rz", BASE).decode().split("\0")[:-1]:
        fields, path = entry.split("\t", 1)
        tree[path] = fields.split()[2]
    log_ids = [oid for _, files in events.values() for path, pair in files.items()
               if DAILY.fullmatch(path) for oid in pair]
    data = blobs([*tree.values(), *log_ids])
    original = {}
    end = [sha for sha, _ in events.values()].index(BASE) + 1
    base = dict(list(events.items())[:end])
    owners = defaultdict(list)
    for event, (_, files) in events.items():
        for path, (before, after) in files.items():
            if DAILY.fullmatch(path):
                old = dict(sections(path, data.get(before, b"").decode("utf-8-sig")))
                new = dict(sections(path, data[after].decode("utf-8-sig")))
                added = new.keys() - old.keys()
                require(not added or added == {event}, f"{event} heading mismatch in {path}")
                if added:
                    require(event not in original, f"duplicate new heading {event}")
                    original[event] = new[event]
            if event in base and path in tree:
                owners[path].append(event)
    check_log(events, original)
    require(len(base) == 43 and len(tree) == 187 and tree.keys() == owners.keys(),
            "unexpected baseline size or incomplete history")
    logs = {}
    for path, oid in tree.items():
        if DAILY.fullmatch(path):
            logs.update(sections(path, data[oid].decode("utf-8-sig")))
    check_log(base, logs)
    return render(base, logs, owners, tree, data)


def render(events, logs, owners, tree, data):
    url = f"{URL}/blob/{BASE}"
    rows = {}
    for path, oid in tree.items():
        if path.endswith(".csv"):
            records = csv.reader(io.StringIO(data[oid].decode("utf-8-sig"), newline=""))
            width = len(next(records))
            rows[path] = 0
            for record in records:
                require(len(record) == width, f"ragged CSV {path}")
                rows[path] += 1
    out = [
        "# 工作索引 · AS-001 至 AS-009N", "",
        f"固定于 [2026-12-15 的 {BASE[:7]} 快照]({URL}/tree/{BASE})。"
        f"共 {len(events)} 次提交、{len(tree)} 个文件、{len(rows)} 张 CSV 表。"
        "后续工作见[项目首页](../README.md)与[每日日志](../logs/daily/)。", "",
        "## 从事件查到原始改动", "",
        "点击标题打开当日记录，点击提交查看该次改动的全部文件。"
        "变更数含日志。最初 42 次提交的完整哈希均出现在后续事件的记录中。"
        "最后一项的后续核验不属于此快照。", "",
        "| 序号 | 事件 | 日志原题 | 提交及差异 | 变更文件数 |",
        "|---:|---|---|---|---:|",
    ]
    for n, (event, (commit, files)) in enumerate(events.items(), 1):
        path, line, title, _ = logs[event]
        out.append(f"| {n} | {event} | [{title}]({url}/{path}?plain=1#L{line}) | "
                   f"[{commit[:7]}]({URL}/commit/{commit}) | {len(files)} |")
    out.extend(["", "## 从文件回查所属事件", "",
                "按路径排序。首次与末次按此快照的提交顺序统计，文件链接固定到该版。"
                "对象号取 Git blob 哈希前 12 位。CSV 按解析后的记录计数，去掉表头。"
                "不同表中的同一指令、配对、训练种子和汇总行不能叠加为独立试验。", ""])
    folders = defaultdict(list)
    for path in sorted(tree):
        folders[posixpath.dirname(path) or "根目录"].append(path)
    for folder, paths in folders.items():
        out.extend([f"### {folder} · {len(paths)} 个文件", "",
                    "| 文件 | 首次 | 末次 | 对象号 | CSV 数据行 |", "|---|---|---|---|---:|"])
        for path in paths:
            first, last = owners[path][0], owners[path][-1]
            out.append(f"| [{posixpath.basename(path)}]({url}/{path}) | {first} | {last} | "
                       f"{tree[path][:12]} | {rows.get(path, '—')} |")
        out.append("")
    out.extend(["## 本地核验", "",
                "在完整克隆的根目录运行以下命令。只需 Git 和 Python 3.9 以上的标准库。", "",
                "~~~sh", "python tools/check_history.py", "~~~", "",
                "默认只读。核对固定快照的 Git 对象、CSV 列数和本索引，检查主线提交与新增日志编号、"
                "后续记录中的完整提交哈希，以及当前 Markdown 和 HTML 中的相对文件路径。"
                "新增但未提交的记录单列。链接检查不访问外网，不核对标题锚点。"
                "引用哈希不证明当时推送成功，当前远端仍需另行核对。", "",
                "重建本页时加 --write。索引截止点保持不变，不读取本地波形、权重或封存测试响应。", ""])
    return "\n".join(out)


def working_tree(events):
    paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode()
    files = {p for p in paths.split("\0") if p and (ROOT / p).is_file()}
    folders = {str(parent).replace("\\", "/") for p in files for parent in Path(p).parents}
    logs = {}
    count = 0
    for path in sorted(files):
        if not path.endswith((".md", ".html")):
            continue
        text = (ROOT / path).read_text(encoding="utf-8-sig")
        if DAILY.fullmatch(path):
            for event, section in sections(path, text):
                require(event not in logs, f"duplicate log heading {event}")
                logs[event] = section
        links = re.findall(r'\]\(\s*<?([^\s)>]+)', text)
        links += re.findall(r"""(?:href|src)=["']([^"']+)["']""", text)
        for link in links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(parsed.path)))
            require(target in files or target in folders, f"{path} missing target {link}")
            count += 1
    check_log(events, logs)
    return count, sorted(logs.keys() - events.keys())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate docs/history.md")
    args = parser.parse_args()
    require(git("rev-parse", "--is-shallow-repository").strip() == b"false",
            "full clone required")
    events = history()
    require(BASE in [sha for sha, _ in events.values()], "missing baseline on mainline")
    index = snapshot(events)
    if args.write:
        OUT.write_bytes(index.encode())
    require(OUT.is_file() and OUT.read_text(encoding="utf-8") == index,
            "stale docs/history.md, inspect changes before using --write")
    count, pending = working_tree(events)
    print(f"PASS {BASE[:7]}: 43 commits, 187 blobs. Mainline: {len(events)} commits, "
          f"{len(events)-1} subsequent SHA references. {count} relative paths.")
    print("Latest commit exempt:", next(reversed(events)), "Pending:", ", ".join(pending) or "none")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"FAIL {exc}")
