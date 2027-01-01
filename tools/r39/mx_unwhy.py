"""Localize the physical channel that changed. Alerting a different channel does not count as localization."""
from mx_ukfit import *
from mx_ubbranch import TYPES
CHECK=("original","true_level","true_change","true_both","true_history","true_wire_history","actual_plant")
def plan():
    f=KFILES+("mx_unwhy.py","mx_uawire.py","mx_ubbranch.py","mx_ucswap.py",*sorted(files(range(144))),
         DIR/"uawire/summary/done.json",*(DIR/"uawire"/tag(r,i)/"done.json"for r,i in POP))
    return {"summary":Task("mx_unwhy.py",files=f)}
def study():
    v=[];ids=[]
    for j,(r,i)in enumerate(POP):
        p=verify(DIR/"uawire"/tag(r,i));n=json.loads((p/"result.json").read_text())["count"]
        if not n:continue
        ids.extend([j]*n);v.append(dict(np.load(p/"test.npz")))
    x={k:np.concatenate([t[k]for t in v])for k in v[0]};ids=np.array(ids)
    t=x["actual"][:,1,6:]-x["actual"][:,0,6:];base=x["actual"][:,0,6:]
    y=x["pred"].mean(1)[:,:,6:]
    out=[];joint=[]
    for label,I in (("all",ids>=0),("known",ids%4<2),("novel",ids%4>=2)):
        pos=t[I]>1.e-7;severe=t[I]>1.e-7+.05*base[I];v=t[I]
        for j,k in enumerate(CHECK):
            a=y[I,j]>1.e-7
            out.append(dict(group=label,method=k,n=len(pos),increased=int(pos.any(1).sum()),
               any_hit=int((a.any(1)&pos.any(1)).sum()),same_hit=int((a&pos).any(1).sum()),
               channel_positive=int(pos.sum()),channel_hit=int((pos&a).sum()),channel_false=int((a&~pos).sum()),
               high=int(severe.any(1).sum()),high_same_warning=int((a&severe).any(1).sum())))
        for i in range(6):
            sel=np.arange(i,24,6)
            a=pos[:,sel];h=severe[:,sel];others=np.delete(pos,sel,axis=1);rest=np.delete(severe,sel,axis=1)
            joint.append(dict(group=label,axis=i+1,n=len(v),risk=int(a.any(1).sum()),only=int((a.any(1)&~others.any(1)).sum()),
                high=int(h.any(1).sum()),only_high=int((h.any(1)&~rest.any(1)).sum()),**{f:int(a[:,l].sum())for l,f in enumerate(("Irms","Trms","Ipeak","Tpeak"))},
                **{f:int(h[:,l].sum())for l,f in enumerate(("highIrms","highTrms","highIpeak","highTpeak"))}))
    return out,joint
def availability():
    d=mixed(list(range(144)))
    changed=d["true"][:,1]-d["true"][:,0]
    pre=d["subject"]*12+6*d["stage"]+d["h"]*2+d["rep"]
    force=(changed[:,:2]< -1.e-7).all(-1)
    task=force&(changed[:,2:6]<=1.e-7).all(-1)
    motor=(changed[:,6:]<=1.e-7).all(-1)
    feasible=task&motor
    rows=[]
    for title,s in (("all",d["subject"]>=0),("known",d["subject"]%4<2),("novel",d["subject"]%4>=2)):
        for label,mask in (("selected",d["role"]==1),("denied",d["role"]==2),("other_pass",d["role"]==3),("all_trials",d["role"]<=3),("with_perturbations",d["role"]>0)):
            I=mask&s;y=feasible&I
            rows.append(dict(group=title,kind=label,n=int(I.sum()),contexts=len(np.unique(pre[I])),force=int((force&I).sum()),
                  task=int((task&I).sum()),motor=int((motor&I).sum()),joint=int(y.sum()),opportunities=len(set(pre[y])),
                  added_to_chosen=len(set(pre[y])-set(pre[feasible&(d["role"]==1)&s])),systems=len(set(d["subject"][y]))))
    assert rows[1]["n"]==5138 and rows[0]["n"]==1667
    return rows
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);t,a=study();q=availability()
    export(out/"localize.csv",t);export(out/"axes.csv",a);export(out/"offers.csv",q)
    result(dict(roles=len(q),pairs=833,alerts=len(t)))
