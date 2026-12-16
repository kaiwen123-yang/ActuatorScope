"""Generate an air-gapped P14 dashboard from aggregate tables."""
from pathlib import Path
import argparse
import csv
import json

BASE=Path(__file__).resolve().parents[1]
DEST=BASE/"docs/P14实时闭环对照.html"


def subset(name,keys,keep=lambda row:True):
    def val(x):
        if x=="NA" or x=="":
            return None
        try:
            return round(float(x),9)
        except ValueError:
            return x
    with (BASE/"results"/("p14_"+name+".csv")).open(encoding="utf-8-sig") as fp:
        return [{k:val(row[k]) for k in keys.split()} for row in csv.DictReader(fp) if keep(row)]


def build():
    data=dict(
        phase=subset("cause_steps","task method tick time_ms delta prior_rms next_rms low high changed"),
        clock=subset("clock_repeat_matches","receiver task window ties matched different attempts conditional_rate",
                   lambda x:x["receiver"] in ["legacy","fifo3","grid3"] and x["window"]!="bounded_history"),
        runtime=subset("runtime_summary","version backend method parents tracking slots ontime first registered packet_us_p99",
                   lambda x:x["method"] in ["gn","fork","plain","gru"]),
        win=subset("window_summary","root task cut method segments slots first live clock ideal registered parents"),
        delta=subset("window_pairs","root task metric method cut reference other_cut mean low high",
                   lambda x:x["metric"]=="clock" and x["method"]=="fork"),
        one=subset("onecore_summary","task backend model segments slots first live tracking registered"),
        cache=subset("cache_summary","task cache model segments slots first live tracking registered"),
        risk=subset("risk_summary","task method regret_mrad relative_over1 over5 switches worst1_mrad",
                    lambda x:x["split"]=="evaluation" and x["method"] in ["gn","bridge","guard","risk_raw","legacy"]),
        closed=subset("risk_closed","task method episodes tracking_mrad worse_over1 peak_harm_mrad"))
    assert list(map(len,data.values()))==[420,56,16,80,70,40,40,25,25],list(map(len,data.values()))
    css=(BASE/"tools/p13_viewer.html.in").read_text(encoding="utf-8").split("<style>")[1].split("</style>")[0]
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    assert "</script" not in payload.lower()
    return Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8").replace("__CSS__",css).replace("__DATA__",payload)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=cli.parse_args()
    html=build()
    if args.write:
        DEST.write_bytes(html.encode("utf-8"))
    assert DEST.read_text(encoding="utf-8")==html
    print("PASS P14 dashboard",len(html.encode("utf-8")))
