"""Index the second part of the frozen research history after the P08R catalogue."""
import argparse
from pathlib import Path
from urllib.parse import quote
from check_history import ROOT, URL, DAILY, sections, history, git

LAST = "6e9f623814c007b6942f7f1b103f45b686c9c10d"
FIRST = "8f79059feadea80092ec1207e576253dfb864cd0"
DOC = ROOT/"docs/28_P08R至P17事件索引.md"


def render():
    data={}
    for f in git("ls-tree","-r","--name-only",LAST).decode().splitlines():
        if DAILY.fullmatch(f):
            data.update(sections(f,git("show",LAST+":"+f).decode("utf-8-sig")))
    rows=["# P08R 之后至 P17R 的 108 项主线事件","",
          "[首批 127 项研究与纠错](18_全量事件索引.md) · [当前首页](../README.md) · [本轮总结](27_P17研究结论与下一阶段.md)","",
          "按主线提交顺序续编号，快照止于 AS-P17R。事件号链接到当时提交，日志标题链接到该快照对应行。报告列只列该提交直接改动的实验说明。完整差异中还有代码、文档和结果。事件数包含设计、更正和复核，不能当成独立实验数。",""]
    date=""
    for n,(event,(sha,files)) in enumerate(history().items(),1):
        if n==127:
            assert sha==FIRST
        if n<=127:
            continue
        path,line,title,_=data[event]
        day=Path(path).stem
        if date!=day:
            date=day
            rows.extend(["## "+day,"","|序号|事件|日志与复算依据|实验报告|","|---:|---|---|---|"])
        reports=[]
        for fn,(_,blob) in files.items():
            if fn.startswith("experiments/") and fn.endswith(".md") and int(blob,16):
                reports.append(f"[{Path(fn).stem}]({URL}/blob/{sha}/{quote(fn)})")
        title=title.replace("|","｜")
        rows.append(f"|{n}|[{event}]({URL}/commit/{sha})|[{title}]({URL}/blob/{LAST}/{path}?plain=1#L{line})|"
                    +(" · ".join(reports) or "—")+"|")
        if sha==LAST:
            assert n==235 and event=="AS-P17R"
            break
    else:
        raise ValueError("missing P17R on first-parent history")
    return ("\n".join(rows)+"\n").encode()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    content=render()
    if args.write:
        DOC.write_bytes(content)
    assert DOC.read_bytes()==content
    print("PASS 127 earlier + 108 additional mainline events through 6e9f623")
