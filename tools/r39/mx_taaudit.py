"""Keep fit and calibration costs separate. Never use these outputs to rank unobserved parents."""
from mx_tabfit import inputs,DIR,TOP,Task,F,Path,np,json,os,sys,result,export,read,SPLIT
from tm_program import masks
from tab_value import labels,value
def plan():
    return {"summary":Task("mx_taaudit.py",files=F+inputs("fit")+inputs("cal")+("mx_tabfit.py","tm_program.py"))}
def report(group):
    d=read(group);y=d["labels"]
    m=masks(y,y[:,:,0:1,0:1,0:1])
    q=value(labels(y));rows=[];cost=[]
    for u,amount in enumerate((0,280,-280)):
        for t,ending in enumerate((10,18)):
            z=m["full"][:,:,u,t];v=m["high"][:,:,u,t]
            score=q[:,:,u,t]
            for j,k in enumerate(("stay","plain","stops","effort","both")):
                rows.append(dict(group=group,n=len(y),probe_urad=amount,cut=ending,method=k,
                   task=int(m["task"][:,:,u,t,j].all(1).sum()),full=int(z[:,:,j].all(1).sum()),high=int(v[:,:,j].any(1).sum()),
                   utility=float(score[:,:,j].mean()),both_planned=int(z.all(1).any(-1).sum()),individual=int(z.any(-1).all(1).sum())))
            y0=y[:,:,0,0,0];p=y[:,:,u,t,1];err=p-y0
            peak=(err[:,:,18:30]>1.e-7).any(1)
            high=(p[:,:,18:30]>1.05*y0[:,:,18:30]+1.e-7).any(1)
            cost.append(dict(group=group,n=len(y),probe_urad=amount,cut=ending,
              peak_bad=int(peak.any(-1).sum()),peak_high=int(high.any(-1).sum()),any_bad_in_stay=int((y[:,:,u,t,0,18:30]-y0[:,:,18:30]>1.e-7).any((1,2)).sum()),
              **{"I"+str(j+1) if j<6 else "T"+str(j-5):int(peak[:,j].sum())for j in range(12)}))
    return rows,cost
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    rows=[];c=[]
    for s in SPLIT:
        a,b=report(s);rows.extend(a);c.extend(b)
    export(out/"rates.csv",rows);export(out/"budget.csv",c);result(dict(rows=len(rows),interventions=len(c)))
