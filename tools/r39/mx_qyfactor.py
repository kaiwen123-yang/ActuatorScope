"""Exploratory three-factor diagnostic on already inspected QX sense parents.
No outcome is read by the selector. Rerun its legal histories with old signed menus.
"""
from mx_qxmenu import history,worlds,policy_trace
from mx_qxsense import RULES,ARM
from mx_qxarena import forecast,metrics,choose,ensemble,pack,controller,load_control,weigh,sw_sample,plant
from mx_qxscore import GRID,tables,scorevals
from qx_stats import *
from dx_duet import save
from itertools import product
import sys,os
CELLS=tuple(product(range(2),repeat=3))
LABELS=tuple(''.join(map(str,t))for t in CELLS)
def interaction(q):
    d=q-q[:,:,:1]
    return d-d[:,:1]
def actions(r,i,m,ws,nets):
    path=verify(DIR/"qxsense"/("plan"+name(r,i)))
    a=dict(np.load(path/"sealed.npz"))
    s=sw_sample(r,i);records=[]
    for j,w in enumerate(ws):
        for pulse in (0,1):
            pkt,_,h,x,z,cmd=history(s,m,w[0],r,i,bool(pulse))
            np.testing.assert_array_equal(cmd,a["cmd"][j,pulse]);assert h==a["hyp"][j,pulse]
            b=worlds(pkt,m)
            tr=np.stack([np.stack([policy_trace(b[base],v,f)[1]for v,f in
                     zip(a["moves"][j,pulse],a["feedback"][j,pulse])])for base in (0,3,6)])
            records.append(dict(obs=x,hidden=z,hyp=h,trace=tr,gain=a["gain"][j,pulse],prior=pkt[1][0],past=pkt[1][1]))
    d=pack(records);q0=metrics(d,d["trace"][...,5:,:43])
    q1=metrics(d,forecast(d,nets[0])[0]);dual=metrics(d,forecast(d,nets[1])[0])
    select=lambda q:choose(q,d["gain"],d["hyp"],ARM).reshape(3,2)
    for tag,q in (("physical",q0),("nodual",q1),("read",dual)):
        np.testing.assert_array_equal(select(q),a["picks"][:,:,RULES.index(tag)])
    # Add only the learned change in mechanism x action effect; preserve nominal branch.
    change=interaction(dual)-interaction(q1)
    assert not change[:,0].any() and not change[:,:,0].any()
    idx=[];arms=[]
    for active,neural,use in CELLS:
        mode=a["take"].astype(int)*active
        q=(q1 if neural else q0)+use*change
        idx.append(select(q)[np.arange(3),mode]);arms.append(mode)
    plant.robot.cache_clear()
    return dict(idx=np.stack(idx,1),arms=np.stack(arms,1),center=d["hyp"].reshape(3,2))
def propose(r,i,out):
    m=load_control(["fuse"]);ws=weigh();nets=[ensemble(k)for k in ("nodual","coupled")]
    rows=pack([actions(r,j,m,ws,nets)for j in range(i,i+4)])
    save(out/"sealed.npz",**rows)
    result(dict(root=r,start=i,cells=LABELS))
def bid(r,i):return name(r,4*(i//4))
def close(out):
    scored=[];picked=[];triggers=[]
    for r,i in GRID:
        with np.load(dep(bid(r,i))/"sealed.npz")as f:
            ix=f["idx"][i%4];mode=f["arms"][i%4]
        z=np.load(verify(DIR/"qxsense"/name(r,i))/"truth.npz")["y"]
        y=z[np.arange(3)[:,None,None],np.arange(4)[None,:,None],mode[:,None,:],ix[:,None,:]]
        assert y.shape==(3,4,8,40)
        scored.append(np.concatenate([z[:,:,0,:1],y],2));picked.append(ix);triggers.append(mode)
    pairs=[]
    for a,b,c in CELLS:
        left=LABELS[4*a+2*b+c]
        for level,x in enumerate((a,b,c)):
            if x:pairs.append((left,LABELS[4*a+2*b+c-2**(2-level)]))
    y=np.stack(scored);idx=np.stack(picked);arms=np.stack(triggers)
    s=tables(out,"factor",y,("hold",*LABELS),pairs,{})
    choices=[]
    for x,z in pairs:
        j=LABELS.index(x);k=LABELS.index(z)
        switch=((idx[:,:,j]!=idx[:,:,k])|(arms[:,:,j]!=arms[:,:,k])).any(1)
        a=s["joint"][:,j+1];b=s["joint"][:,k+1]
        choices.append(dict(method=x,ref=z,parents=len(idx),changed=int(switch.sum()),
               gained=int((a&~b).sum()),lost=int((b&~a).sum())))
    export(out/"changes.csv",choices)
    result(dict(roots=[4070031,4070032],parents=len(y),cells=LABELS,matched_picks=144*3*2*3))
def plan():
    files=receipt("qxsense")+receipt("qxfit")+("mx_qxsense.py","mx_qxmenu.py","mx_qxarena.py","mx_qxscore.py","qx_stats.py")
    j={bid(r,i):Task("mx_qyfactor.py",(r,i),files=files)for r,i in GRID if i%4==0}
    j["summary"]=Task("mx_qyfactor.py",("close",),tuple(j))
    return j
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="close":close(out)
    else:propose(int(sys.argv[1]),int(sys.argv[2]),out)
