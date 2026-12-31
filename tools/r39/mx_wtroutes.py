"""Predict counterfactual packets at the actual observation instant, not interval means.
At run time a second copy of the low-level law receives debiased *arrived* packets only."""
from mx_wutrial import POP,OPTIONS as BASE,SRC as EARLY
from mx_wdtrial import (collect,packseq,sw_sample,weigh,load_control,tag,setup,plant,np)
from mx_wyfit import load,predict,name,SEEDS,F
from mx_wykernel import operator
from zv_fast import compute,packet,build
from wt_center import detached,project
from zk_forecast import sim,controls
from zs_basis import matrix
from mx_flow import DIR,verify,Task,result,dep
from pathlib import Path
import sys,os,json
PRE=tuple(dict.fromkeys(EARLY+F+("mx_wtroutes.py","mx_wutrial.py","mx_wyfit.py","mx_wykernel.py",
       *tuple(DIR/"wyfit"/name(k,j)/"done.json"for k in ("joint","recurrent")for j in SEEDS))))
KINDS=("physical","neural","gru","anchor")
def meter(o):
    # At h[50*t], positions and currents are states before the new command affects the plant.
    h=o["h"][::50]
    return np.column_stack((h[:,24:30],h[:,12:18]))
def replay(w,target):
    u=project(w,target)
    y=sim(detached(w,u),log=True)
    assert abs(controls(y)-u).max()<1.e-8
    return meter(y),u
def routes(ctx,z,B,R):
    w=ctx[0][0];x=ctx[-1]
    K=operator(w);d=build(x)
    base=sim(w,log=True);alt=sim(w,z,log=True)
    u=controls(base);response=controls(alt)-u
    obs=meter(base)
    v=x["W"][:,43:49].reshape(234,60)
    coeff=np.linalg.lstsq(matrix(),z.flatten(),rcond=None)[0]
    assert abs(matrix()@coeff-z.flatten()).max()<1.e-8 and abs(coeff[:12]).max()<1.e-9
    y0,u0=replay(w,u);y1,u1=replay(w,u+response)
    gap=max(abs(y0-obs).max(),abs(y1-meter(alt)).max(),abs(u1-controls(alt)).max())
    assert gap<1.e-8
    data=[(response,meter(alt)-obs)];amount=[]
    for i,model in enumerate((B,R)):
        h=predict(d,K[None,None],model)
        desired=h["z"][0,0,:,43:].astype(float)
        D=h["W"][0,0,:,43:].astype(float).reshape(234,60)
        # Retain the nonlinear baseline action and learn the *change* in its command response.
        inc=response+((D-v)@coeff).reshape(39,6)
        assert abs(inc[:5]).max()<1.e-8
        inc[:5]=0.
        y,t=replay(w,u+inc)
        data.append((t-u,y-obs))
        amount.append(float(abs(inc-response).max()))
        if not i:
            a,b=replay(w,desired);g,j=replay(w,b+inc);center=(j-b,g-a)
    data.append(center)
    U,H=map(np.stack,zip(*data))
    causal=max(abs(U[:,:5]).max(),abs(H[:,:6]).max())
    assert causal<1.e-8 and np.isfinite(U).all()and np.isfinite(H).all(),causal
    U[:,:5]=0.;H[:,:6]=0.
    return dict(U=U,H=H,z=z,gap=gap,causal=causal,correction=np.array(amount))
def single(r,i,m,ws,n,read,B,R):
    s=sw_sample(r,i);p=verify(DIR/"wutrial"/tag(r,i))
    with np.load(p/"locked.npz")as a:
        slot=BASE.index("primary");z=a["actions"][:,slot];u=a["origin"]
        assert not a["tap"][:,slot].any()
    rows=[]
    for j,weights in enumerate(ws):
        a,d=collect(s,m,weights[0],r,i,0)
        np.testing.assert_array_equal(u[j],d["cmd"])
        ctx=compute(packet(a,d,n),read)
        rows.append(routes(ctx,z[j],B,R))
    plant.robot.cache_clear()
    return packseq(rows)
N=6
def batches():return list(range(0,len(POP),N))
def work(j,out):
    m,ws,n,reader,*_=setup();B=load("joint");R=load("recurrent")
    d=packseq([single(r,i,m,ws,n,reader,B,R)for r,i in POP[j:j+N]])
    np.savez(out/"plans.npz",**d)
    result(dict(n=N,j=j,maxerr=float(d["gap"].max()),causal=float(d["causal"].max()),maxcorrection=float(d["correction"].max())))
def label(j):return "group"+str(j)
def plan():
    q={}
    for j in batches():
        p=tuple(DIR/"wutrial"/tag(r,i)/"done.json"for r,i in POP[j:j+N])
        q[label(j)]=Task("mx_wtroutes.py",(j,),files=PRE+p)
    q["summary"]=Task("mx_wtroutes.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(label(j))/"result.json").read_text())for j in batches()]
        result(dict(n=sum(t["n"]for t in a),methods=KINDS,maxgap=max(t["maxerr"]for t in a),
              causal=max(t["causal"]for t in a),correction=max(t["maxcorrection"]for t in a)))
    else:work(int(sys.argv[1]),out)
