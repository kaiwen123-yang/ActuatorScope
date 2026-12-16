"""Generate the standalone, aggregate-only evidence browser. Standard library."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"docs/联合结果浏览器.html"


def pack(budgets):
    inventory = {}
    def read(key,columns,keep=lambda row:True):
        path = ROOT/"results"/f"p11_{key}.csv"
        data = path.read_bytes().replace(b"\r\n",b"\n")
        inventory[path.name] = hashlib.sha256(data).hexdigest()[:12]
        rows = csv.DictReader(data.decode("utf-8-sig").splitlines())
        def convert(s):
            if s in ("","NA"):
                return None
            try:
                x = float(s)
                return int(x) if x.is_integer() else round(x,7)
            except ValueError:
                return s
        return [{c:convert(row[c]) for c in columns.split()} for row in rows if keep(row)]
    runs = {}
    for steps in budgets:
        base = f"train{steps}_"
        runs[steps] = dict(
            curve=read(base+"curve","model seed step validation_mrad delta_mrad",
                       lambda x:x["model"] in ("fork","static","gru","transformer","no_bias","naid_full")),
            models=read(base+"models","model seed task position effect regret tracking q95_effect"),
            pairs=read(base+"pairs","baseline metric change lo hi",lambda x:x["metric"]!="wrong"),
            risk=read(base+"risk","model seed policy covered_parents accepted actual_switch "
                      "conditional_regret_mrad tracking_mrad mean_width width_unit accepted_worse_gray"),
            roll=read(f"control_rolling{steps}","task method seed rolling first d_first lo_first hi_first "
                      "d_bank4 lo_bank4 hi_bank4"),
            cost=read(f"head_cost{steps}","model p50_ms p99_ms head_budget_ms timely actual_switch tracking_mrad"))
    common = dict(
        tasks=read("tasks","task firmware ties parents matched_pairs different max_share H_mrad "
                   "MDD_mrad G1_minus_G0_mrad A1 A2 A3 A4"),
        worlds=read("world_bank","worlds position_mrad effect_mrad trajectory_regret_mrad "
                    "cost_regret_mrad unanimous unanimous_wrong"),
        feedback=read("feedback_precision","method position_mrad effect_mrad regret_mrad "
                      "regret_minus_none lo hi",lambda x:x["init"]=="rebuilt"),
        early=read("control_early","lead stage p99 ready fork_used fit_used light_used full_mrad"),
        arm=read("arm_graph_contrasts","split reference metric avg baseline mean_diff lower95 upper95"),
        adapt=read("real_transfer_contrasts","dataset split right files cuts left_mrad right_mrad "
                   "diff_mrad lower_mrad upper_mrad",lambda r:r["left"]=="fork_best_plus"))
    return dict(runs=runs,inputs=inventory,**common)


def render(budgets):
    data = json.dumps(pack(budgets),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    template = Path(__file__).with_name("p11_viewer.html.in").read_text(encoding="utf-8")
    assert template.count("__DATA__")==1 and "</script" not in data.lower()
    return template.replace("__DATA__",data)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview",action="store_true",help="midpoint preview in ignored local/")
    cli.add_argument("--write",action="store_true")
    a = cli.parse_args()
    output = render([2500] if a.preview else [2500,20000])
    path = ROOT/"local/p11/preview.html" if a.preview else REPORT
    if a.write:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(output.encode())
    assert path.read_text(encoding="utf-8")==output
    print("verified",path.name,len(output.encode()),"bytes")
