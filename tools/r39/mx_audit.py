"""Independent re-count of the MX2 scenario table and post hoc sensitivity flags."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from mx_flow import DIR,verify,verify_graph,write
from base39 import export

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def avg(r,k):
    return np.mean([float(v[k]) for v in r])

def report(folder):
    assert not folder.exists()
    folder.mkdir(parents=True)
    total=0;summary=[];interaction=[];diagnostics=[];counts={}
    for task in ("pad","brake","lift","pull"):
        size=32 if task=="pad" else 64
        g=verify(DIR/"wave"/("stats_"+task))
        r=[row for j in range(size//2) for f in sorted(verify(DIR/"wave"/f"{task}_{j:02}").glob("p*.csv"))
           for row in read(f)]
        assert len({(a["parent"],a["index"])for a in r})==len(r)
        total+=len(r)
        counts[task]=[len(r),sum(float(a["clips"])>0 for a in r),
                      sum(float(a["sat_ms"])>0 for a in r),sum(float(a["limit_ms"])>0 for a in r)]
        for a in read(g/"means.csv"):
            s=[b for b in r if all(a[k]==b[k]for k in ("mode","case","policy"))]
            assert len(s)==size*int(a["reps"])
            assert len(set(x["parent"] for x in s))==size
            for k in list(a)[6:]:
                assert np.isclose(float(a[k]),avg(s,k),atol=1.e-10,rtol=1.e-12)
            if task=="lift":
                diagnostics.append(dict(mode=a["mode"],case=a["case"],policy=a["policy"],legs=len(s),
                    loaded_at_change=sum(float(x["first16_table_N"])>.05 for x in s),
                    surface_force_3200_3600_under_0p05=sum(float(x["return_table_N"])<.05 for x in s),
                    hand_mean_N=avg(s,"return_N"),support_mean_N=avg(s,"return_table_N"),
                    mean_abs_hand_N=avg(s,"H_mae_N"),worst_balance_N=max(float(x["balance_N"]) for x in s)))
        export(folder/f"mx_{task}.csv",read(g/"means.csv"))
        summary.extend(read(g/"pairs.csv"))
        interaction.extend(read(g/"interaction.csv"))
        if task=="pad":
            strata=[]
            for key in sorted(set((v["mode"],v["case"],float(v["k"]),v["policy"])for v in r)):
                x=[v for v in r if (v["mode"],v["case"],float(v["k"]),v["policy"])==key]
                z=[v for v in r if (v["mode"],v["case"],float(v["k"]),v["policy"])==(*key[:3],"feedback")]
                diff=np.array([avg([w for w in x if int(w["parent"])==i],"press_N")-
                               avg([w for w in z if int(w["parent"])==i],"press_N")for i in range(size)])
                strata.append(dict(mode=key[0],case=key[1],k=key[2],policy=key[3],n=size,
                  diff_vs_feedback=diff.mean(),lower=int((diff<0).sum()),rms=avg(x,"press_N"),
                  peak=avg(x,"peak_N"),worst_peak=max(float(b["peak_N"]) for b in x),
                  zero_count=sum(float(b["zero_ms"])>0 for b in x)))
            export(folder/"mx_stiffness.csv",strata)
    assert total==18304
    assert len(summary)==58 and len(interaction)==29
    export(folder/"mx_pairs.csv",summary)
    export(folder/"mx_interactions.csv",interaction)
    export(folder/"mx_support.csv",diagnostics)
    a=read(verify(DIR/"wave"/"stats_axis")/"axis_summary.csv")
    assert len(a)==50 and all(int(x["n"])==4096 for x in a)
    assert all(float(x["read_gain"])==0. for x in a if x["packets"]=="0")
    export(folder/"mx_axis.csv",a)
    g=verify(DIR/"separate"/"aggregate")
    for source in ("pad_factor","timing"):
        export(folder/f"mx_{source}.csv",read(g/(source+".csv")))
    data=dict(simulation=True,hardware=False,counts_columns=["legs","reference_limited","overrequest","joint_limit"],
              totals=counts,wave=json.loads((verify(DIR/"wave"/"summary")/"result.json").read_text()),
              sensitivity=json.loads((g/"result.json").read_text()))
    write(folder/"mx_totals.json",data)
    print(data)

if __name__=="__main__":
    import sys
    for k in ("wave","separate"):verify_graph(k,True)
    report(Path(sys.argv[1]))
