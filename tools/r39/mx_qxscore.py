"""Correct the interleaved-root split in qxdelta and score sealed decisions."""
import numpy as np,os,json
from qx_stats import *
from mx_qxarena import key,FORE,POL,ACTIVE,SLOTS,leg
from dx_contactctl import joint_contact
from mx_qxmenu import SEEDS
import mx_qxdelta
from mx_qxcross import CASES
GRID=tuple(sorted(ids()))
assert len(set(GRID))==144 and all(r==ROOTS[j//72] and i==j%72 for j,(r,i) in enumerate(GRID))
def scorevals(y,base):
    d=y-base;g=-d[...,1];z=joint_contact(y,base)
    all12=lambda x:x.all((1,2))
    return dict(task=all12(z["task"]),joint=all12(z["joint"]),large=all12(z["joint"]&(g>.01)),
            over5=z["over5"].any((1,2)),both_gain=all12(z["force"]),slide_large=all12(g>.01),
            effort=all12(~z["burden"]),full_N=-d[...,0].mean((1,2)),slide_N=g.mean((1,2)),
            min_slide_N=g.min((1,2)),worst_I_A=d[...,np.r_[16:22,28:34]].max((1,2,4)),
            worst_T_Nm=d[...,np.r_[22:28,34:40]].max((1,2,4)))
def tables(out,tag,y,methods,pairs,menus,base=None):
    if base is None:base=y[:,:,:,:1]
    assert y.shape==(144,3,4,len(methods),40) and np.isfinite(y).all()
    s=scorevals(y,base);x=np.stack(list(s.values()),-1)
    rows,ci=compare(methods,x,list(s),pairs,("task","joint","large","over5","slide_N","full_N"))
    for a in rows:
        for f in list(s)[:7]:a[f]=int(round(a[f]*a["n"]))
    export(out/(tag+"_control.csv"),rows);export(out/(tag+"_pairs.csv"),ci)
    if menus:
        tab=[]
        for group,ix in panels():
            for menu,slots in menus.items():
                tab.append(dict(group=group,menu=menu,n=len(ix),**{c:int(s[c][ix][:,slots].any(1).sum())
                 for c in ("task","joint","large","slide_large","effort")}))
        export(out/(tag+"_coverage.csv"),tab)
    return s
def errors(out,traces,states):
    cols=["force_N","current_A","shaft_Nm","dforce_N","dcurrent_A","dshaft_Nm","dIpeak_A","dTpeak_Nm"]
    r,p=compare(FORE,np.stack(traces),cols,[("coupled",k)for k in FORE if k!="coupled"])
    export(out/"preview.csv",r);export(out/"preview_pairs.csv",p)
    methods=FORE[1:]
    r,p=compare(methods,np.stack(states),["force_N","speed_rad_s","shaft_Nm"],[("coupled",k)for k in methods if k!="coupled"])
    export(out/"state.csv",r);export(out/"state_pairs.csv",p)
def drift(pred,y):
    # One parent, six models x three seeds x four suffix conditions x six candidate rules.
    groups=[0,*ACTIVE]
    d=pred.transpose(1,0,2,3,4)[:,:,None,groups].astype(float)-y[None,:,:,groups,:,:].astype(float)
    d0=d[:,:,:,1:]-d[:,:,:,:1]
    z=pred.transpose(1,0,2,3,4)[:,:,None,groups,:,31:].max(-2)-y[None,:,:,groups,:,31:].max(-2)
    z=z[:,:,:,1:]-z[:,:,:,:1]
    rms=lambda a:np.sqrt((a*a).mean(tuple(range(1,a.ndim))))
    return np.stack([rms(a[...,sl])for a in (d,d0)for sl in (slice(0,1),slice(3,9),slice(9,15))]+
                    [rms(z[...,:6]),rms(z[...,6:])],1)
def blind_test(y,cross):
    # Unobserved suffixes and two integration densities of the independently run scorer.
    # Fix historical seed 43201 to match the four-cell diagnostics.
    z=y[0,:,:3,:];f=cross["y"]
    delta=(f[:,None,1:]-f[:,None,:1])-(z[None,:,1:]-z[None,:,:1])
    score=lambda a:abs(a).reshape(4,-1).mean(1)
    return np.stack([score(delta[...,sl])for sl in (1,slice(16,22),slice(22,28),slice(28,34),slice(34,40))],1)
def close(out):
    table=[];traces=[];states=[];held=[];calls=0;picks=[]
    for r,i in GRID:
        p=verify(DIR/"qxarena"/name(r,i));q=verify(DIR/"qxarena"/key(r,i))
        calls+=json.loads((p/"result.json").read_text())["calls"]
        with np.load(p/"truth.npz")as a,np.load(q/"sealed.npz")as t:
            v={k:t[k][i%6]for k in ("wave","state","pick")}
            pick=v["pick"];np.testing.assert_array_equal(pick,a["pick"]);picks.append(pick)
            y=a["y"];sel=np.concatenate((np.broadcast_to(np.arange(8),(3,8)),pick),1)
            rows=np.take_along_axis(y,sel[:,None,:,None],axis=2);table.append(rows)
            traces.append(drift(v["wave"],a["wave"]))
            e=v["state"][:,None]-a["state"][:,:,None]
            states.append(np.stack([np.sqrt((e[...,sl]**2).mean((0,1,3)))for sl in
                                  (slice(0,1),slice(1,7),slice(7,13))],-1))
            with np.load(verify(DIR/"qxcross"/name(r,i))/"diagnostic.npz")as x:
                held.append(blind_test(y,x))
    r,p=compare(CASES,np.stack(held),["dslide_N","dIrms_A","dTrms_Nm","dIpeak_A","dTpeak_Nm"],
        [(CASES[3],CASES[2]),(CASES[1],CASES[0]),(CASES[2],CASES[0])])
    export(out/"held.csv",r);export(out/"held_pairs.csv",p)
    errors(out,traces,states)
    methods=(*SLOTS,*["choose_"+t for t in POL])
    pairs=[("weak","full"),("full","blind"),("choose_coupled","nr")]+[
        ("choose_coupled","choose_"+k)for k in POL if k!="coupled"]
    s=tables(out,"main",np.stack(table),methods,pairs,{"original3":[1,2,5],"new5":list(ACTIVE),
                        "all7":list(range(1,8)),"rt2":[2,5],"rt3":[1,2,5]})
    d=np.stack(picks)
    export(out/"choices.csv",[dict(model=k,hold=int((d[:,:,j]==0).sum()),parents=144,choices=432,
         changed=int((d[:,:,j]!=d[:,:,POL.index("coupled")]).any(1).sum()))for j,k in enumerate(POL)])
    return dict(calls=calls,n=144,logical=144*12*8,slots=SLOTS,policies=POL)
def plan():
    files=("mx_qxdelta.py","mx_qxcross.py","qx_stats.py","mx_qxarena.py","mx_qxmenu.py","mx_qxfit.py")
    return {"correct":Task("mx_qxscore.py",("correct",),files=files+receipt("qxcross")+receipt("qxdelta")),
            "held":Task("mx_qxscore.py",("held",),files=files+receipt("qxarena")+receipt("qxcross"))}
if __name__=="__main__":
    import sys
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="correct":
        mx_qxdelta.ids=lambda:GRID
        result(mx_qxdelta.analyze(out))
    else:result(close(out))
