"""Conservative sum of recorded physical-simulation calls, never a sample-size estimate.
Each actual-call source is used once. Prediction-only passes and original angle checks are omitted."""
from pathlib import Path
import json
REP=Path(__file__).resolve().parents[2]/"experiments/r39"
ITEMS={
 "zkprofile":"zk_motion_result","zkbench":"zk_bench_result","zkconesum":"zk_pilot_result",
 "zkwitness":"zk_witness_result","zkcontrol":"zk_control_result","zkactive":"zk_active_result","zkhold":"zk_hold_result",
 "zldata":"zl_data_result","zlpilot":"zl_pilot_result","zlprice":"zl_press_result","zltrial":"zl_test_result","zlrepeat":"zl_rep_result",
 "zmloop":"zm_loop","zmsearch":"zm_search","zmshadow":"zm_shadow","zmtrial":"zm_test_result","zmextra":"zm_hold_result",
 "zmtimecheck":"zm_recheck_result","zncheck":"zn_grid_result",
 "zpseal":"zp_data_result","zrlate":"zr_sim_result","zsdata":"zt_signed_result",
 "zupilot":"zu_local_result","zufuture":"zu_hold_result",
 "zxprice":"zx_replay_result","zxtrial":"zx_test_result","zytrial":"zy_test_result",
 "zatrial":"za_test_result","zbfield":"zb_score_result","zcnoise":"zc_more_result","zcsurvive":"zc_retained_result",
 "zetrial":"ze_new_result","zfcase":"zb_fifth_result","zfstep":"zb_second_result","zfnoise":"zc_case_result",
 "zftransfer":"zf_fresh_result","zgwait":"zg_delay_result","zghold":"zg_rep_result",
 "zhdata":"zh_data_result","zhtrial":"zh_test_result","zipre":"zi_test_result","zihold":"zi_hold_result",
 "zjswitch":"zj_policy_result","zjfuture":"zj_noise_result","zjrisk":"zj_risk_result"}
def volume():
    hist=[]
    assert len(ITEMS)==len(set(ITEMS.values()))
    for g,f in ITEMS.items():
        p=REP/(f+".json")
        data=json.loads(p.read_text(encoding="utf8"))
        key={"zxtrial":"actual","zatrial":"scored","zfstep":"scored","zcsurvive":"added"}.get(g,"calls")
        if g in ("zrlate","zsdata","zhdata","zpseal"):
            q=data["groups"]if g=="zpseal"else data
            v=sum(row["calls"]for row in q.values())
            path="groups.*.calls"if g=="zpseal"else "*.calls"
        else:v=data[key];path=key
        assert isinstance(v,int)and v>=0
        hist.append(dict(graph=g,source=p.name,field=path,executions=v))
    return hist
if __name__=="__main__":
    rows=volume()
    print(json.dumps(dict(records=len(rows),executions=sum(a["executions"]for a in rows))))
