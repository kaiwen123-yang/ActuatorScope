"""Reproduce R38 comparators and summarize the new arm correction by held record and axis."""
from base39 import *
import arm_read39 as fit
from arm_read39 import R,OPTIONS,prior,FAMILIES
from collections import defaultdict


def score():
    v=fit.panel("validation")
    old=table(DOC.parent/"r38/coupling_records.csv")
    locked=read(R/"frozen.json")
    orig={(r["split"],r["family"],r["model"],r["scope"]):r for r in old}
    rows,axis=[],[]
    maximum=0.
    replay=0.
    for j,fam in enumerate(FAMILIES):
        f,m=fit.files(j)
        assert sha(m)==locked["records"][str(j)]and read(m)["sha"]==sha(f)
        replay=max(replay,read(m)["gap"])
        a=load(f)
        take=a["index"]
        label=v["y"][take]
        error=np.stack([a[str(s)]-label[:,None]for s in SEEDS])
        for r in np.unique(v["rec"][take]):
            mask=v["rec"][take]==r
            key=v["family"][take][mask][0]
            info=dict(split="all"if j==0 else "omit_family",group=str(key),windows=int(mask.sum()))
            e=error[:,mask]
            by_record=np.sqrt(np.mean(e**2,axis=(1,3))).mean(0)
            by_axis=np.sqrt(np.mean(e**2,axis=1)).mean(0)
            pooled=np.linalg.norm(e,axis=1).transpose(0,1,3,2)
            check=np.linalg.norm(pooled,axis=-1).mean(0)/np.sqrt(mask.sum()*6.)
            np.testing.assert_allclose(check,by_record,rtol=0.,atol=1.e-11)
            for i,name in enumerate(OPTIONS):
                if i<3:
                    own=orig[info["split"],str(key),"mlp"if i<2 else "linear","complete"if i==1 else "local"]
                    oldscore=np.array([float(own["rms_mrad"])/1000.,float(own["rms_A"])])
                    maximum=max(maximum,float(abs(by_record[i]-oldscore).max()))
                    assert maximum<1.e-10
                rows.append(dict(**info,method=name,angle_mrad=by_record[i,0]*1.e3,current_A=by_record[i,1],
                      angle_delta_mrad=(by_record[i,0]-by_record[0,0])*1.e3,current_delta_A=by_record[i,1]-by_record[0,1],
                      worst_angle_mrad=by_axis[i,:,0].max()*1000.,worst_current_A=by_axis[i,:,1].max()))
                for k in range(6):
                    axis.append(dict(**info,axis=k+1,method=name,angle_mrad=by_axis[i,k,0]*1.e3,current_A=by_axis[i,k,1]))
    summary=[]
    for key in ("all","omit_family"):
        for name in OPTIONS:
            a=[r for r in rows if r["split"]==key and r["method"]==name]
            assert len(a)==12 and sum(q["windows"]for q in a)==5946
            fields=["angle_mrad","current_A","angle_delta_mrad","current_delta_A"]
            q=np.array([r["angle_delta_mrad"]for r in a])
            i=np.array([r["current_delta_A"]for r in a])
            summary.append(dict(split=key,method=name,records=12,
                **{k:np.mean([row[k]for row in a])for k in fields},angle_better=int((q<0.).sum()),
                current_better=int((i<0.).sum()),both=int(((q<0.)&(i<0.)).sum()),
                worst_delta_mrad=q.max(),worst_delta_A=i.max(),max_mrad=max(r["angle_mrad"]for r in a),
                max_A=max(r["current_A"]for r in a)))
    timing=table(R/"source_times.csv")
    stamps=[]
    for part in ("train","validation"):
        for can in sorted({a["source"]for a in timing}):
            data=[a for a in timing if a["source"]==can and a["part"]==part]
            stamps.append(dict(part=part,can=can,records=len(data),points=sum(int(a["windows"])for a in data),
                   old=sum(int(a["prior_or_equal"])for a in data),min_ms=min(float(a["min_ms"])for a in data),
                   mean_medians_ms=np.mean([float(a["median_ms"])for a in data]),max_ms=max(float(a["max_ms"])for a in data)))
    for label,target in [("arm_records",rows),("arm_axes",axis),("arm_summary",summary),("arm_clock",stamps)]:
        export(R/(label+".csv"),target)
    write(R/"audit.json",dict(version=signed(__file__,fit.__file__),locked=sha(R/"frozen.json"),
        geometry=sha(R/"geometry.json"),records=len(rows),axes=len(axis),scores=len(summary),
        matches=72,maximum_gap=maximum,local_cpu_replay=replay))
    print(len(rows),len(axis),len(summary),maximum,replay,flush=True)


if __name__=="__main__":
    score()
