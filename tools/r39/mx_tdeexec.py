from mx_tdeplan import (FILES,DIR,Task,tag,verify,dep,result,export,Path,os,json,sys,np,POP,NAMES,RULES)
from mx_tagexec import replay,KEYS
from tt_columns import statistics
from tm_program import masks
from tc_score import paired
from mx_tddplan import GROUP,job,METHODS
from tdd_wave import LABELS
TESTS=(("transfer","initial"),("transfer","levels"),("transfer","action"),("transfer","physical_full"),
       ("transfer","physical"),("transfer","cross"),("transfer","physical4"),("transfer","tl4"),
       ("transfer","raw_transfer"),("transfer","mass_gain"),("transfer","small_inputs"),
       ("initial","physical4"),("initial","tl4"),("physical_full","initial"))
def plan():
    f=FILES+(DIR/"tdeplan/summary/done.json",DIR/"tddscore/summary/done.json")
    q={tag(r,i):Task("mx_tdeexec.py",(r,i),files=f+(DIR/"tdeplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_tdeexec.py",("summary",),tuple(q),files=tuple(
        DIR/"tddscore"/job(r,i)/"done.json"for r,i in POP[::GROUP]))
    return q
def tables(y,b,pop):
    assert y.shape==(len(pop),8,len(NAMES),56) and np.isfinite(b).all()
    t=statistics(y,NAMES,pop,TESTS,4)
    t["accuracy"]=[];t["effects"]=[]
    means=b.mean(1)
    for j,k in enumerate(RULES):
        row=dict(zip(KEYS,means[:,j].mean(0)))
        row["past_peak"]=int(b[:,:,j,-1].any(1).sum())
        t["accuracy"].append(dict(method=k,n=len(pop),**row))
    idx=np.arange(len(pop));roots=np.array(pop)[:,0]
    for a,c in TESTS:
        d=means[:,RULES.index(c)]-means[:,RULES.index(a)]
        for l,k in enumerate(KEYS[:-1]):
            t["effects"].append(dict(left=a,right=c,metric=k,**paired(d[:,l],idx,roots,True)))
    return t
def association(y):
    data=[]
    for r,i in POP[::GROUP]:
        with np.load(verify(DIR/"tddscore"/job(r,i))/"score.npz")as f:data.append(f["metrics"])
    B=np.concatenate(data)
    assert B.shape[:3]==(len(POP),2,len(METHODS))
    d=masks(y,y[:,:,:1])["full"].all(1)
    records=[]
    for q,p in enumerate(("P1","P2")):
        for m in ("shaft_mNm","load_N","speed_mrad_s"):
            gap=B[:,q,METHODS.index("initial"),1,LABELS.index(m)]-B[:,q,METHODS.index("transfer"),1,LABELS.index(m)]
            gain=d[:,NAMES.index("transfer")].astype(int)-d[:,NAMES.index("initial")]
            for name,ind in (("up",gap>0.),("down",gap<0.),("tie",gap==0.)):
                records.append(dict(policy=p,forecast=m,improvement=name,n=int(ind.sum()),gained=int((gain[ind]==1).sum()),
                   lost=int((gain[ind]==-1).sum()),preserved=int((gain[ind]==0).sum())))
    return records
def grade(out):
    m=[];v=[];d=[]
    for r,i in POP:
        p=dep(tag(r,i))
        with np.load(p/"results.npz")as f:m.append(f["y"]);v.append(f["accuracy"])
        d.append(json.loads((p/"result.json").read_text()))
    a=np.stack(m)
    t=tables(a,np.stack(v),POP);t["association"]=association(a)
    for k,rows in t.items():export(out/(k+".csv"),rows)
    result(dict(n=len(POP),cells=len(POP)*8,logical=len(POP)*8*len(NAMES),actual=sum(u["calls"]for u in d),
         max_gap=max(u["gap"]for u in d)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"tdeplan"/tag(r,i))/"policies.npz")as f:x=dict(f)
        a,c=replay(r,i,x)
        np.savez(out/"results.npz",**a);result(c)
