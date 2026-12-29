"""Check numerical consistency across public DX tables without any raw trajectories or external packages."""
import csv
import json
import math
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2]/"experiments/r39"
CONTROL=("dx_phase_test","dx_band","dx_rate_performance","dx_surfplan","dx_budget","dx_front","dx_advance",
         "dx_octloop","dx_bstream","dx_jointmodel_closed","dx_banktest_control","dx_issue_performance","dx_replan_control")
MODELS=(("dx_octet",780),("dx_separate",600),("dx_head",456))

def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="")as source:return list(csv.DictReader(source))

def check(ok,why):
    if not ok:raise ValueError(why)

def counts(row):
    n=int(row.get("conditions",row["n"]))
    a,b,c,d,e,f=[int(row[k])for k in ("force","kinematic","task","joint","burden","over5")]
    check(0<=d<=c<=b<=a<=n,("task cascade",row))
    check(0<=f<=e<=n-d,("load",row))
    for field in ("large","above01","joint_timely","timely_joint","both_on_time","accepted_joint"):
        if row.get(field):check(0<=int(row[field])<=d,(field,row))
    for field in ("timely_task","task_timely","accepted_task"):
        if row.get(field):check(0<=int(row[field])<=c,(field,row))
    if row.get("both_on_time"):check(int(row["both_on_time"])<=int(row["timely_joint"]),row)
    check(0<int(row["n"])<=n,("parent count",row))

def matched(prefix,total):
    entries=rows(prefix+"_scores")
    table={(r["method"],r["group"]):r for r in entries}
    check(len(entries)==len(table),prefix)
    comparisons=rows(prefix+"_pairs")
    check(len(comparisons)==total,prefix)
    seen=set();gaps=[]
    for row in comparisons:
        a,b=table[(row["method"],row["group"])],table[(row["reference"],row["group"])]
        check(int(a["n"])==int(b["n"])==int(row["n"]),row)
        key=(row["group"],row["method"],row["reference"],row["metric"])
        check(key not in seen,key);seen.add(key)
        col=row["metric"]
        value=float(a[col])-float(b[col])
        effect,lo,hi=[float(row[k])for k in ("delta","lo","hi")]
        gap=max(abs(value-effect),abs((lo+hi)*.5-effect))
        check(lo<=effect<=hi and gap<1.e-9 and math.isfinite(value),key)
        check(0<=int(row["lower"])<=int(row["n"]),row)
        gaps.append(gap)
    return max(gaps)

def history_checks():
    series=defaultdict(list)
    for q in rows("dx_prefixbarrier_history"):
        series[q["method"],q["reference"]].append(q)
    check(len(series)==16,"prefix pairs")
    for r in rows("dx_prefixbarrier_bound"):
        rec=series[r["method"],r["reference"]]
        check([int(q["ms"])for q in rec]==list(range(0,3201,50)),r)
        for name in ("any","tracking","position","contact","load","current_peak","shaft_peak","current_rms","shaft_rms"):
            curve=[int(q[name])for q in rec]
            check(0==curve[0]<=curve[-1]<=288 and sorted(curve)==curve,(name,r))
        for time in (700,950,1000,1250,1350,2300):
            check(rec[time//50]["any"]==r["by_"+str(time)],r)
        check(int(rec[-1]["any"])+int(r["final_possible"])==288,r)
    for r in rows("dx_height_timing"):
        q=series[r["prefix"],r["reference"]][int(r["ms"])//50]
        check(r["locked"]==q["any"]and int(r["peak_over5"])<=int(q["load"]),r)
    for r in rows("dx_height_classification"):
        check(int(r["correct_blocked"])+int(r["correct_open"])==int(r["correct"]),r)
        check(int(r["correct_blocked"])<=int(r["blocked"])<=int(r["conditions"]),r)
    return sum(map(len,series.values()))

def choices():
    decision=rows("dx_valueaudit_changed")
    actual={(q["method"],q["reference"]):q for q in rows("dx_banktest_control")}
    for r in decision:
        a,b,c,d,e=[int(r[k])for k in ("masked","read","gained","lost","retained")]
        check(a==d+e and b==c+e and c+d<=int(r["switched"])<=int(r["conditions"]),r)
        if r["group"]=="all":
            prefix="pulse_"if r["preparation"]=="pulse"else ""
            for key,method in (("masked","mask"),("read","read"),("known","known")):
                check(actual[prefix+method,r["reference"]]["joint"]==r[key],r)
    allmenus=rows("dx_valueaudit_funnel")
    for r in allmenus:
        total=int(r["conditions"])
        passed=[int(r[k])for k in ("force","motion","task","joint")]
        check(sum(int(r[k])for k in ("no_force","lost_position","lost_contact","lost_load","joint"))==total,r)
        check(passed==sorted(passed,reverse=True),r)
        check(int(r["best_fixed"])+int(r["possible_increment"])==passed[-1]==int(r["perfect_information"]),r)
        check(3*int(r["all_three"])<=int(r["best_fixed"])and int(r["above01"])<=passed[-1],r)
    return len(decision)+len(allmenus)

def timing():
    count=0
    for name in ("dx_rate_totals","dx_issue_counts"):
        for r in rows(name):
            n=int(r["n"]);late=int(r["late"]if "late"in r else r["missed"])
            check(n*64==int(r["packets"])and n-int(r["complete"])<=late,r)
            if "entered"in r:
                check(0<=int(r["applied"])<=int(r["entered"])<=int(r["ready"])<=int(r["before_guard"])<=n,r)
                check(int(r["applied"])+int(r["nonzero_discarded"])==int(r["nonzero"]),r)
            count+=1
    return count

def perturbations():
    original=rows("dx_replan_control")[0]
    counts(original)
    trials=(dict(original,joint="289"),dict(original,over5="289"),dict(original,n="0"),dict(original,large="289"))
    for bad in trials:
        try:counts(bad)
        except ValueError:continue
        raise AssertionError("invalid denominator or inconsistent count was accepted")
    return len(trials)

def main():
    n=0
    for table in CONTROL:
        v=rows(table);check(v,table)
        for r in v:counts(r)
        n+=len(v)
    gaps=[matched(k,total)for k,total in MODELS]
    report=dict(controls=n,control_tables=len(CONTROL),paired_estimates=sum(t for _,t in MODELS),
        max_paired_gap=max(gaps),prefix_points=history_checks(),timing_rows=timing(),opportunity_rows=choices(),
        rejected_invalid=perturbations())
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
