"""A deterministic policy lookup uses the precommitted action in each history, without condition-wise outcome selection."""
from yr_signal import *
from mx_qxscore import scorevals
from mx_ylgrade import paired,diagnostics,groups
from mx_ylexec import LABELS as LT
from mx_yqexec import LABELS as QT
from mx_yhgrade import LABELS as HT
def outcomes(k,r,i):
    if k=="old443":
        y=H.tag(r,i)
        x=np.load(verify(DIR/"yhbench"/y)/"base.npz")["y"]
        z=np.load(verify(DIR/"yhexec"/y)/"closed.npz")["y"]
        return np.concatenate((x,z),2),HT
    if k=="old446":
        return np.load(verify(DIR/"ylexec"/H.tag(r,i))/"control.npz")["y"],LT
    return np.load(verify(DIR/"yqexec"/H.tag(r,i))/"scores.npz")["y"],QT
def input_files(keys):
    paths=[]
    for k in keys:
        for r,i in PANELS[k]:
            for m in (("yhbench","yhexec")if k=="old443"else ("ylexec",)if k=="old446"else ("yqexec",)):
                paths.append(DIR/m/H.tag(r,i)/"done.json")
        paths.append(DIR/("yractive"if k=="held"else"yrprior")/k/"done.json")
    return F+("yr_score.py","mx_yractive.py","mx_yrprior.py","mx_ylgrade.py","mx_yhgrade.py","mx_yqgrade.py","mx_qxscore.py",
              "mx_ylexec.py","mx_yqexec.py","qx_stats.py","dx_contactctl.py",*paths)
def evaluate(k):
    x=np.load(verify(DIR/("yractive"if k=="held"else"yrprior")/k)/"choice.npz")
    w=x["gate"];dose=x["dose"]
    y,L=zip(*(outcomes(k,*p)for p in PANELS[k]));y=np.stack(y);L=L[0]
    methods=("hold","wa","short",*RULES)
    rows=[];pairs=[];trigger=[];details=[]
    for j,a in enumerate(dimension(k)):
        b="smaller"if k=="old443"else "small"if k=="old446"else "small_"+a
        orig=y[:,:,:,L.index(a)];mild=y[:,:,:,L.index(b)]
        base=y[:,:,:,0];swap=w[:,j]
        z=np.where(swap[:,:,None,:,None],mild[:,:,:,None],orig[:,:,:,None])
        table=np.concatenate([y[:,:,:,[0,L.index("ref_wa"),L.index("ref_short")]],z],3)
        assert np.array_equal(z[:,:,:,0],orig)and np.array_equal(z[:,:,:,-1],mild)
        contrasts=[("T1","as_is"),("T1","always"),("T1","wa"),("T1","all_peak"),("T1","scenario"),("T1","neural"),
                     ("all_peak","as_is"),("global","as_is"),("scenario","as_is"),("always","as_is")]
        score,R,C=paired(PANELS[k],table,methods,contrasts,(),None,67803+j)
        rows.extend(dict(panel=k,model=a,**r)for r in R)
        pairs.extend(dict(panel=k,model=a,**r)for r in C if r["group"]in ("all","new_family","batch1","batch2")and r["metric"]in
                         ("task","joint","over5","slide_N","large"))
        high=(orig[...,16:]>1.05*base[...,16:]+1.e-7).any(2)
        for name,risk in (("T1",high[...,18]),("any",high.any(-1))):
            for h,label in enumerate(RULES):
                used=swap[:,:,h];q=used.any(1);event=risk.any(1)
                command=np.where(used,dose[:,j,:,1],dose[:,j,:,0])
                trigger.append(dict(panel=k,model=a,channel=name,rule=label,n=len(y),histories=used.size,
                        with_event=int(event.sum()),enabled=int(q.sum()),activation=int(used.sum()),
                        risky=int(risk.sum()),flagged=int((risk&used).sum()),missed=int((risk&~used).sum()),
                        false=int((~risk&used).sum()),parents_missed=int((risk&~used).any(1).sum()),
                        high_after=int(score["over5"][:,methods.index(label)].sum()),mean_mrad=float(command.mean()*1000.)))
        for h,(r,i)in enumerate(PANELS[k]):
            if not high[h].any():continue
            details.append(dict(panel=k,model=a,root=r,parent=i,high=int(high[h].any(-1).sum()),T1=int(high[h,:,18].sum()),
                   max_signal=float(x["risk"][h,j,:,0].max()),max_scenario=float(x["risk"][h,j,:,3].max()),
                   selected=int(swap[h,:,1].sum()),remaining=int(score["over5"][h,methods.index("T1")])))
    return rows,pairs,trigger,details
def report(keys):
    out=Path(os.environ["MX_OUT"]);data=[evaluate(k)for k in keys]
    for name,sets in zip(("scores","paired","trigger","misses"),zip(*data)):
        xs=[v for a in sets for v in a]
        if xs:export(out/(name+".csv"),xs)
    result(dict(panels=keys,n=sum(len(PANELS[k])for k in keys),rule="T1",threshold=.02,methods=len(RULES)))
