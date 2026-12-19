"""Build an offline first-party report from the P15 evidence tables."""
import argparse
import csv
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
FILE=ROOT/"docs/P15模型规模与反事实预测.html"


def load(name,columns,keep=lambda r:True):
    def parse(x):
        if x in ("","NA"): return None
        try: return round(float(x),9)
        except ValueError: return x
    with (ROOT/"results"/("p15_"+name+".csv")).open(encoding="utf-8") as f:
        return [{k:parse(row[k]) for k in columns.split()} for row in csv.DictReader(f) if keep(row)]


def build():
    cols="parents segments position effect regret energy state cut_load worst1"
    data={}
    for p in ("repeat","shift"):
        data[p]=load(p+"_summary","task model params "+cols)
        data[p+"_pairs"]=load(p+"_pairs","model control metric mean low high",lambda r:r["task"]=="0"
                       and r["metric"] in ("position","effect","regret","state","energy"))
    data["depth"]=load("depth_summary","panel task name "+cols)
    data["roll"]=load("three_summary","method task parents tracking worst5 over1 seeds histories")
    data["final"]=load("final_summary","panel model task parents histories seeds first tracking worst5 over1")
    assert len(data["final"])==140
    data["replica"]=load("replica_summary","model task parents segments seeds tracking worst5 over1")
    data["diff"]=load("replica_pairs","model control task mean low high better worse")
    assert len(data["replica"])==40 and len(data["diff"])==70
    data["routes"]=load("paths_summary","panel size case decisions changed_first position effect regret")
    data["clock"]=load("clock_policy","panel task policy regret worst1 over5")
    assert len(data["depth"])==380 and len(data["clock"])==170 and len(data["roll"])==75
    assert len(data["routes"])==32 and len(data["shift"])==len(data["repeat"])==240
    css=(ROOT/"tools/p13_viewer.html.in").read_text(encoding="utf8").split("<style>")[1].split("</style>")[0]
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "</script" not in payload
    return Path(__file__).with_suffix(".html.in").read_text(encoding="utf8").replace("__STYLES__",css).replace("__DATA__",payload)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    if p.parse_args().write:
        FILE.write_bytes(build().encode())
    assert FILE.read_text(encoding="utf8")==build()
    print("PASS offline P15 report",FILE.stat().st_size)
