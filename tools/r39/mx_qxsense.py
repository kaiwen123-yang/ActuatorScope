"""Value of reading a probe response with the same actions, lower loop and clock.
Only k<=19 packets schedule the tap. Response routing is a second, later decision.
"""
from mx_qxmenu import (history,menu,slopes,derivatives,worlds,policy_trace,scene)
from mx_qxarena import (ids,name,load_control,weigh,sw_sample,plant,forecast,metrics,choose,
    execute_now,ensemble,pack,save,setup,Task,DIR,result,dep,verify,verify_graph,FILES,INIT,label)
from pathlib import Path
import os,sys,numpy as np
RULES=("read","mask","guard","physical","nodual","gru","gain")
ARM=(1,2,3)
def offer(s,m,w,r,i,geo,qr,pulse):
    pkt,_,h,a,z,cmd=history(s,m,w,r,i,pulse)
    b=slopes(derivatives(worlds(pkt,m)))
    # Candidate construction deliberately has no access to h or the just-observed reports.
    mv,fb,g=menu(pkt,0,0,b,geo,qr)
    trace=[]
    for j in (0,3,6):
        W=b[j]["estimate"]
        trace.append(np.stack([policy_trace(W,v,f)[1]for v,f in zip(mv[:4],fb[:4])]))
    return dict(moves=mv[:4],feedback=fb[:4],gain=g[:4],obs=a,hidden=z,hyp=h,cmd=cmd,
                trace=np.stack(trace),prior=pkt[1][0],past=pkt[1][1])
def route(d,nets):
    h=d["hyp"];gain=d["gain"];m=len(h)
    # Mask the high level, retaining packet count and clock in the lower loop.
    blind=dict(d)
    for k in ("obs","hidden"):
        blind[k]=d[k].copy();blind[k][:,20:]=blind[k][:,19:20]
    f,_=forecast(d,nets["coupled"]);b,_=forecast(blind,nets["coupled"])
    q=metrics(d,f)
    mask=metrics(d,b)
    pv=metrics(d,d["trace"][...,5:,:43])
    physical=choose(pv,gain,h,ARM)
    choices=[choose(q,gain,h,ARM),choose(mask,gain,np.zeros(m,int),ARM),
             choose(q,gain,h,ARM,True,True),physical]
    for key in ("nodual","gru"):
        pred,_=forecast(d,nets[key])
        choices.append(choose(metrics(d,pred),gain,h,ARM))
    choices.append(np.argmax(gain,axis=1))
    # No post-probe information in this conflict test. Only natural rows are used to trigger.
    paths=np.stack([choose(mask,gain,np.full(m,j),ARM)for j in range(3)],1)
    return np.stack(choices,axis=1),np.ptp(paths,axis=1)>0
def prepare(r,i):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    geo,qr=scene(s,m,ws[0][0],r,i);a=[]
    for w in ws:
        row=[offer(s,m,w[0],r,i,geo,qr,p)for p in (False,True)]
        for k in ("obs","hidden","cmd"):np.testing.assert_array_equal(row[0][k][:20],row[1][k][:20])
        a+=row
    d=pack(a);nets={k:ensemble(k)for k in ("coupled","nodual","gru")}
    pick,go=route(d,nets)
    # Perturb unread post-cut evidence; verify the early decision and masked paths are unchanged.
    if i==0:
        check=dict(d);check["hyp"]=(d["hyp"]+1)%3
        for k in ("obs","hidden"):
            check[k]=d[k].copy();check[k][:,20:]=0
        pick2,go2=route(check,nets)
        np.testing.assert_array_equal(pick2[:,1],pick[:,1]);np.testing.assert_array_equal(go2,go)
    plant.robot.cache_clear()
    return dict(**{k:v.reshape(3,2,*v.shape[1:])for k,v in d.items()if k in ("moves","feedback","hyp","cmd","gain")},
                picks=pick.reshape(3,2,len(RULES)),take=go[::2])
def actuate(r,i,d,ws=None):
    m=load_control(["fuse"]);ws=weigh()if ws is None else ws;s=sw_sample(r,i)
    totals=[];calls=0
    for j,w in enumerate(ws):
        scenarios=[]
        for rep in (0,1):
            for sub in (2,4):
                records=[]
                for pulse in (0,1):
                    y=[];commands={};prior=None
                    for t in range(4):
                        z,f=d["moves"][j,pulse,t],d["feedback"][j,pulse,t]
                        k=z.tobytes()+f.tobytes()
                        if k not in commands:
                            a=execute_now(s,m,w[0],r,i,z,f,rep,sub,bool(pulse));calls+=1
                            if sub==2:np.testing.assert_array_equal(a["cmd"][:25],d["cmd"][j,pulse])
                            if prior is not None:np.testing.assert_array_equal(prior,a["cmd"][:25])
                            prior=a["cmd"][:25]
                            commands[k]=a["y"]
                        y.append(commands[k])
                    records.append(np.stack(y))
                scenarios.append(np.stack(records))
        totals.append(np.stack(scenarios))
    plant.robot.cache_clear()
    return np.stack(totals),calls
def plan():
    verify_graph("qxfit",True)
    files=FILES+("mx_qxarena.py",)+tuple(DIR/"qxfit"/label(k,j)/"done.json"for k in ("coupled","nodual","gru")for j in INIT)
    jobs={}
    for r,i in ids():
        t=name(r,i)
        jobs["plan"+t]=Task("mx_qxsense.py",("plan",r,i),files=files)
        jobs[t]=Task("mx_qxsense.py",("eval",r,i),("plan"+t,))
    return jobs
if __name__=="__main__":
    mode,r,i=sys.argv[1:];r=int(r);i=int(i);out=Path(os.environ["MX_OUT"])
    if mode=="plan":
        x=prepare(r,i);save(out/"sealed.npz",**x)
        result(dict(root=r,i=i,trigger=int(sum(x["take"])),methods=RULES))
    else:
        x=dict(np.load(dep("plan"+name(r,i))/"sealed.npz"));y,count=actuate(r,i,x)
        assert np.isfinite(y).all();save(out/"truth.npz",y=y)
        result(dict(root=r,i=i,calls=count,logical=96))
