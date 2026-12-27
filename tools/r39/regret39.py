"""Decision loss ledger. Measure units are mrad for track, A and Nm for load."""
from base39 import *
from oracle39 import T, result, read_locked
from choices39 import P, METHODS, CELLS, TAGS, KINDS, sample
from scipy.stats import t
import closed38 as sim

R=P/"report"
R.mkdir(exist_ok=True)
L=("iPeak","iRMS","sPeak","sRMS","gIPeak","gIRMS","gSPeak","gSRMS")


def decision(g,feasible,estimate,ok):
    assert g.shape==estimate.shape==ok.shape==feasible.shape and not g[:,0].any()
    assert feasible[:,0].all() and ok[:,0].all()
    n=len(g)
    ix=np.arange(n)
    maximum=lambda mask:np.max(np.where(mask,g,-np.inf),axis=1)
    best=lambda mask:np.argmax(np.where(mask,estimate,-np.inf),axis=1)
    positive=estimate>.01
    positive[:,0]=True
    admitted=positive&ok
    take=best(admitted)
    safe=best(admitted&feasible)
    raw=g[ix,take]
    bad=~feasible[ix,take]
    qualified=np.where(bad,0.,raw)
    top=maximum(feasible)
    allow=maximum(ok&feasible)
    passgain=maximum(admitted&feasible)
    parts=dict(denied=top-allow,threshold=allow-passgain,rank=passgain-g[ix,safe],unsafe=g[ix,safe]-qualified)
    assert all(parts[s].min()>=-1.e-10 for s in ("denied","threshold","rank"))
    assert not parts["unsafe"][~bad].any()
    np.testing.assert_allclose(sum(parts.values()),top-qualified,atol=1.e-11,rtol=0)
    return take,maximum,dict(oracle=top,qualified=qualified,gain=raw,loss=top-qualified,**parts,
        inadmissible=bad,selected=take!=0,harm=raw< -sim.EPS,denied_any=(~ok&feasible&(g>.01)).any(-1),
        missed_best=~ok[ix,np.where(feasible,g,-np.inf).argmax(1)])


def values(true,estimate,geo,layer):
    ix=np.arange(len(true))
    g=true[...,0]
    risk=true[...,[1,2,3,4,9,10,11,12]]
    exposed=risk>sim.EPS
    feasible=~exposed.any(-1)
    only=~exposed[:,:,:4].any(-1)
    width=4 if layer=="sample" else 8
    mask=estimate[:,:,1:1+width]>sim.EPS
    ok=~mask.any(-1)
    guessed=estimate[...,0]
    take,maximum,row=decision(g,feasible,guessed,ok)
    interested=np.abs(g[:,2:])>.01
    # Origin-based objective is evaluated on the same predicted trajectories.
    pred_sign=guessed[:,2:]>0.
    origin_sign=geo[:,2:]>0.
    truth_sign=g[:,2:]>0.
    k=row["oracle"]
    d=risk[ix,take]
    loss_at_origin=decision(g,feasible,geo,ok)[2]
    row.update(sample_only=maximum(only),grid_gap=maximum(only)-k,
        missed_grid=only[ix,take]&~feasible[ix,take],
        large=(d>.01).any(-1),selected_origin=loss_at_origin["qualified"],
        delta_change=(pred_sign!=origin_sign).mean(-1),direction_wrong=((pred_sign!=truth_sign)&interested).sum(1),
        origin_wrong=((origin_sign!=truth_sign)&interested).sum(1),direction_total=interested.sum(1),
        gain_mae=abs(g[:,2:]-guessed[:,2:]).mean(-1))
    pressure=[]
    for j,name in enumerate(L):
        item=dict(component=name,native=int(j>=4),seen=int(j<width),
             selected_violation=(d[:,j]>sim.EPS).mean(),selected_max_increase=d[:,j].max(),
             selected_bad_only=((d>sim.EPS).sum(1)==1).__and__(d[:,j]>sim.EPS).mean())
        if j<width:
            rest=~np.delete(mask,j,axis=-1).any(-1)
            single=maximum(rest&feasible)-maximum(ok&feasible)
            alone=k-maximum(feasible&~mask[:,:,j])
            item.update(denied_if_only=alone.mean(),restored_if_removed=single.mean(),
              diff_mae=abs(estimate[:,2:,j+1]-risk[:,2:,j]).mean())
        else:
            item.update(denied_if_only="",restored_if_removed="",diff_mae="")
        pressure.append(item)
    return row,pressure


def check():
    # The last term is signed when an unsafe choice masks a harmful backup.
    g=np.array([[0.,-1.,2.]])
    ok=np.ones_like(g,bool)
    f=np.array([[True,True,False]])
    a=decision(g,f,abs(g),ok)[2]
    assert a["unsafe"][0]==-1. and a["rank"][0]==1.


def report():
    check()
    assert read(OUT/"state/reveal2.report.json")["success"]==16
    groups={}
    details,causes=[],[]
    source={}
    for tag,kind in CELLS:
        f=result(tag,kind)
        r=load(f)
        source[f.name]=sha(f)
        bank=r["delta"]
        assert bank.shape==(1024,87,13)
        records=list(read_locked(tag,kind))
        menu=np.concatenate([records[0]["plans"][:,0],*[rec["plans"][:,1,10:]for rec in records]],1)
        assert digest(menu)==r["commands_hash"].tobytes().hex()
        for i,(m,x) in enumerate(zip(METHODS,records,strict=True)):
            base=bank[:,:17]
            move=np.concatenate([bank[:,:10],bank[:,17+7*i:24+7*i]],1)
            top=lambda y:np.where((y[:,:,1:]<=sim.EPS).all(-1),y[:,:,0],-np.inf).max(1)
            union=np.maximum(top(base),top(move))
            for j,(scheme,actual) in enumerate(zip(("common","direction"),(base,move))):
                for grid in (("sample","native")if x["delta"].shape[-1]==9 else ("sample",)):
                    meta=dict(group=tag[8:],program=kind,method=m,menu=scheme,filter=grid)
                    row,pr=values(actual,x["delta"][:,j],x["origin"][:,j],grid)
                    row.update(union=union,coverage_loss=union-row["oracle"])
                    assert row["coverage_loss"].min()>=-1.e-10
                    groups.setdefault((m,scheme,grid),[]).append(row)
                    details.append(dict(**meta,parents=512,**{k:a.mean()for k,a in row.items()}))
                    causes.extend([dict(**meta,**d)for d in pr])
    agg=[]
    paired={}
    for (m,scheme,grid),cells in groups.items():
        assert len(cells)==16
        # Cells ordered by parent group, then alternative program on the same parents.
        values0={k:np.stack([r[k]for r in cells]).reshape(4,4,512,2).mean((1,3)).ravel()for k in cells[0]}
        a={k:x.mean() for k,x in values0.items()}
        a.update(sign_error=a["direction_wrong"]/a["direction_total"],
                 origin_sign_error=a["origin_wrong"]/a["direction_total"])
        agg.append(dict(method=m,menu=scheme,filter=grid,parents=2048,**a))
        paired[m,scheme,grid]=values0
    tests=[]
    for (m,menu,grid),s in paired.items():
        if m=="memory":
            continue
        ref=paired["memory",menu,grid]
        for k in ("oracle","qualified","gain","loss","inadmissible","denied","threshold","rank","unsafe"):
            d=ref[k]-s[k]
            # Mean of four equal-size within-group estimates. All remeasurements already collapsed.
            z=d.reshape(4,-1)
            se=np.sqrt(z.var(1,ddof=1).sum()/512)/4.
            tests.append(dict(model=m,menu=menu,filter=grid,metric=k,parents=d.size,memory_minus_model=d.mean(),se=se))
    for r in tests:
        q=t.ppf(1.-.025/len(tests),511)*r["se"]
        r.update(low=r["memory_minus_model"]-q,high=r["memory_minus_model"]+q)
    export(R/"decision_cells.csv",details)
    export(R/"decision_constraints.csv",causes)
    export(R/"decision_means.csv",agg)
    export(R/"decision_differences.csv",tests)
    write(R/"decision_check.json",dict(counts=[len(details),len(causes),len(agg),len(tests)],
        inputs=source,script=signed(__file__),replayed_plan_slots=16*1024*87,locked=sha(P/"locked.json")))
    print(len(details),len(causes),len(agg),len(tests))


if __name__=="__main__":
    report()
