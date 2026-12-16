"""Generate an offline page from the public P13 paired statistics."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def load(name,keys,keep=lambda row:True):
    def value(s):
        if s in ("","NA"):
            return None
        try:
            return round(float(s),9)
        except ValueError:
            return s
    with (ROOT/"results"/f"p13_{name}.csv").open(encoding="utf-8-sig") as f:
        return [{k:value(row[k]) for k in keys.split()} for row in csv.DictReader(f) if keep(row)]


def build():
    data=dict(
       gate=load("contact_menu_repeat_clock","task ties clock pairs matched support_parents different rate low high"),
       single=load("locked_pairs","task comparison parents mean low high win loss",
                   lambda r:r["metric"]=="regret" and r["method"]=="bridge" and r["comparison"]!="bridge_5101"),
       roll=load("roll_pairs","task comparison parents mean low high better worse",
                 lambda r:r["panel"]=="HM" and r["model"]=="bridge"),
       clock=load("paced_summary","run method primary fresh_gn preview backup registered slots tracking"),
       risk=load("switch_summary","task policy segments switches better worse affected_parents over5 parents regret worst1",
                 lambda r:r["panel"]=="R"))
    for row in data["single"]:
        row["better"],row["worse"]=row.pop("win"),row.pop("loss")
    assert [len(v) for v in data.values()]==[40,40,35,24,35]
    text=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "</script" not in text.lower()
    return Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8").replace("__DATA__",text)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    page=ROOT/"docs/P13决策与闭环对照.html"
    content=build()
    if cli.parse_args().write:
        page.write_bytes(content.encode("utf-8"))
    assert page.read_text(encoding="utf-8")==content
    print("Verified P13 offline results",page.stat().st_size)
