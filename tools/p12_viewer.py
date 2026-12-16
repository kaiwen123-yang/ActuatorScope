"""Build the P12 offline comparison from published tables, with no external assets."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name,keys,include=lambda x:True):
    def val(x):
        if x in ("NA",""):
            return None
        try:
            return round(float(x),8)
        except ValueError:
            return x
    with (ROOT/"results"/f"p12_{name}.csv").open(encoding="utf-8-sig",newline="") as f:
        return [{k:val(row[k]) for k in keys.split()} for row in csv.DictReader(f) if include(row)]


def build():
    gate_fields = ("program law lag_ms task model rule parents max_share H_mrad MDD_mrad "
                   "A3_margin A3_lo A3_hi matched matched_parents different A4_fraction A4_lo A4_hi "
                   "A1 A2 A3 A4 joint")
    data = {mode:load("screen_"+mode,gate_fields) for mode in ("dev","repeat")}
    data["model"] = load("signed_controls","panel method metric mean_mrad",
                         lambda x:x["reference"]=="physics" and x["metric"]!="tracking")
    data["base"] = load("signed_controls","panel metric control_mrad",
                         lambda x:x["reference"]=="physics" and x["method"]=="signed")
    data["cmd"] = load("command","task model regret_mrad changed histories")
    data["risk"] = load("risk_summary","split proposal rule parents histories accepted disputed hurt hurt_parents "
                     "conditional_regret_mrad tracking_mrad regret_mrad vs_G0_mrad G0_lo G0_hi",lambda x:x["task"]=="0")
    for window,prefix in enumerate(("ce","ce_load")):
        data[f"window{window}"] = load("control_"+prefix+"_summary","method task parents histories ideal tracking "
            "complete failures fallback",lambda x:x["panel"]=="repeat")
    data["diff"] = load("control_ce_pairs","task reference delta lo hi better parents",
          lambda x:x["panel"]=="repeat" and x["metric"]=="ideal" and x["method"]=="weight49"
          and x["reference"] in ("weight","prior49"))
    assert len(data["repeat"])==len(data["dev"])==960 and len(data["diff"])==10
    common = (ROOT/"tools/p11_viewer.html.in").read_text(encoding="utf8").split("<style>")[1].split("</style>")[0]
    source = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    encoded = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "</script" not in encoded.lower()
    return source.replace("__STYLES__",common).replace("__TABLES__",encoded)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    dest = ROOT/"docs/P12决策实验对照.html"
    s = build()
    if cli.parse_args().write:
        dest.write_bytes(s.encode("utf-8"))
    assert dest.read_text(encoding="utf-8")==s
    print("P12 standalone report verified",dest.stat().st_size)
