"""Paired early intervention, response value, benchmark boundaries and registry."""
from mx_qxscore import tables,GRID,scorevals
from qx_stats import *
from mx_qxsense import RULES
from mx_qxearly import ACTIONS
from dx_contactctl import joint_contact
import os,sys
def solve(out):
    early=[];sense=[];gates=[];choices=[];obs=[];runs=0;gap=0.
    for r,i in GRID:
        t=name(r,i)
        z=dict(np.load(verify(DIR/"qxearly"/t)/"tests.npz"))
        e=z["y"];early.append(e)
        assert (z["before"][:,:,2::2]==0.).all()
        d=verify(DIR/"qxsense"/t)
        runs+=json.loads((d/"result.json").read_text())["calls"]
        v=np.load(d/"truth.npz")["y"]
        a=dict(np.load(verify(DIR/"qxsense"/("plan"+t))/"sealed.npz"))
        c=a["picks"];g=a["take"]
        y=np.load(verify(DIR/"qxarena"/t)/"truth.npz")["y"]
        gap=max(gap,abs(v[:,:,0,0]-e[:,:,0]).max(),abs(e[:,:,0]-y[:,:,0]).max())
        assert gap<1.e-10
        index=lambda p:v[np.arange(3)[:,None],np.arange(4)[None,:],p,c[:,p,0,None],:]
        for pulse in (0,1):np.testing.assert_array_equal(index(pulse),np.take_along_axis(v[:,:,pulse],c[:,pulse,0,None,None,None],axis=2)[:,:,0])
        rows=np.concatenate([v[:,:,:,0],*[np.take_along_axis(v[:,:,p],c[:,None,p,:,None],axis=2)for p in (0,1)],
                             np.where(g[:,None,None],index(1),index(0))[:,:,None]],axis=2)
        gates.append(g);choices.append(c);sense.append(rows)
        obs.append(v)
    s=np.stack(sense);e=np.stack(early);g=np.stack(gates);c=np.stack(choices)
    methods=["natural_hold","pulse_hold"]+[p+"_"+k for p in ("natural","pulse")for k in RULES]+["trigger"]
    assert s.shape==(144,3,4,len(methods),40)
    p=[("pulse_read","natural_read"),("pulse_read","pulse_mask"),("natural_read","natural_mask"),
       ("trigger","natural_read"),("pulse_hold","natural_hold"),("pulse_read","pulse_nodual"),
       ("natural_read","natural_nodual"),("pulse_read","pulse_gru")]
    controls=tables(out,"sense",s,methods,p,{})
    tables(out,"timing",e,ACTIONS,[(ACTIONS[i],ACTIONS[i+1])for i in (1,3,5,7)],
        dict(early=[1,3,5,7],late=[2,4,6,8],either=list(range(1,9))))
    t=np.stack(obs);base=t[:,:,:,:1,:1]
    rows=[]
    for part,ix in panels():
        for k,w in enumerate(("natural","pulse")):
            j=methods.index(w+"_read");l=methods.index(w+"_mask")
            ok=joint_contact(t[ix,:,:,k],base[ix,:,:,0])
            allowed=ok["joint"].all((1,2)).any(-1)
            read=controls["joint"][ix,j];mask=controls["joint"][ix,l]
            differ=(c[ix,:,k,0]!=c[ix,:,k,1]).any(1)
            rows.append(dict(group=part,policy=w,n=len(ix),trigger_any=int(g[ix].any(1).sum()),
                  trigger_all=int(g[ix].all(1).sum()),available=int(allowed.sum()),
                  different=int(differ.sum()),gained=int((read&~mask).sum()),lost=int((mask&~read).sum()),
                  net_full_N=float((controls["full_N"][ix,j]-controls["full_N"][ix,l]).mean())))
    export(out/"information.csv",rows)
    # Transfer audit only. Old campaigns have different contact physics and task endpoints.
    with open("experiments/r39/dx_dir_control.csv")as f:
        old=[v for v in csv.DictReader(f)if v["group"]=="all"and v["policy"]in ("geometry_if","physical","neural")]
    assert len(old)==3 and all(int(v["n"])==240 for v in old)
    export(out/"boundary.csv",[{k:r[k]for k in ("policy","n","controlled","with_release","strict24","violations")}for r in old])
    return dict(roots=ROOTS,parents=144,hold_max=float(gap),early_calls=144*12*9,sense_calls=runs,
                sense_logical=144*12*8,natural_pulse_pairs=144*3,clock="offline")
def plan():
    files=receipt("qxearly")+receipt("qxsense")+receipt("qxarena")
    return {"paired":Task("mx_qxjoin.py",files=files+("mx_qxearly.py","mx_qxsense.py","mx_qxscore.py",
        "qx_stats.py","mx_qxarena.py",Path.cwd()/"experiments/r39/dx_dir_control.csv"))}
if __name__=="__main__":result(solve(Path(os.environ["MX_OUT"])))
