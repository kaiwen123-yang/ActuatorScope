"""Counterfactual scope diagnostic only. No replayed command or real response is used by a live controller.
Cross actual-vs-virtual initial command level and actual-vs-virtual directional command change, in both worlds."""
from mx_worecourse import (R,I,Q,old,grid,episode,conditions,name,EPS,S,init_world,DIR,dep,verify,Task,
                 result,Path,os,sys,np,export,json,play)
from zk_forecast import sim,controls
from mx_zkstate import ensemble
from zp_move import record
from dx_phase import clip_command
from zf_retract import local
LABELS=("AAA","AAV","AVA","AVV","VAA","VAV","VVA","VVV")
DIMS=("force_all","force_slide","xy_all","xy_slide",*("I"+str(i+1)for i in range(6)),*("T"+str(i+1)for i in range(6)))
BASE=S+("mx_worecourse.py","mx_wscross.py","zk_forecast.py","zp_move.py","dx_phase.py","zf_retract.py")
def actual(s,future,density,cmd,ref):
    a=init_world(s,R,I,density,future)
    try:v=np.vstack([a.advance(k,m)for k,m in enumerate(cmd)])
    finally:a.reset_parameters()
    z=v[1250:,50]-ref[1250:,3];p=(v[1250:,44:46]-ref[1250:,:2])*1000.
    j=np.column_stack((v[1250:,24:30],v[1250:,32:38]))
    return np.r_[(z*z).mean(),(z[:1050]**2).mean(),(p*p).sum(1).mean(),(p[:1050]**2).sum(1).mean(),(j*j).mean(0)]
def lock(w,cmd):
    p,m,c,*etc=w["args"];u=w["plan"].copy()
    u[:,:6]=cmd;u[:,6:]=0.
    ctrl=c.copy();ctrl[:2]=0.
    frozen=dict(w,args=(p,m,ctrl,*etc),plan=u,integral=0.)
    t=sim(frozen,log=True)
    return t["y"][np.r_[0:4,6:18]]**2,controls(t)
def first(h,r,b):
    d,y=old();u=d["u"][h,Q];z=d["z"][h,Q]
    s,m,w=episode(h,r,b)
    agent,arr=play(s,m,w,R,I,u,sub=b,rep=r,prepare=True)
    rec=record(agent,arr,ensemble("joint"));base=rec[0]
    return s,m,w,agent.ref,arr,base,u,z,rec[2]
def row(h,r,b,count=97):
    s,m,w,ref,d,base,u,z,past=first(h,r,b)
    Y=[];states=[];clipped=0;diff=[];tapes=[];records=[]
    cache=np.load(verify(DIR/"worecourse"/name(h,r,b))/"jets.npz")["y"]
    for ix,dq in enumerate(grid()[:count]):
        score,cmd=play(s,m,w,R,I,u,z+dq,b,r)
        virtual=sim(base,z+dq,log=True);wire=controls(virtual)
        np.testing.assert_array_equal(d["cmd"],cmd[:25])
        diff.append(float(abs(score-cache[ix]).max()))
        if ix==0:anchors=np.stack((cmd[25:],wire))
        delta=np.stack((cmd[25:],wire))-anchors
        values=[];seq=[]
        for i in range(2):
            for j in range(2):
                raw=anchors[i]+delta[j];v=[];p=cmd[24]
                for t in raw:
                    p,flag=clip_command(t,p,ref["q"])
                    v.append(p);clipped+=int(flag)
                v=np.stack(v)
                if i==j:assert abs(v-(cmd[25:]if not i else wire)).max()<1.e-10
                measured=actual(s,r,b,np.concatenate((cmd[:25],v)),ref["request"])
                predicted,echo=lock(base,v)
                diff.append(float(abs(v-echo).max()))
                if i==j==1:diff.append(float(abs(predicted-virtual["y"][np.r_[0:4,6:18]]**2).max()))
                values.append((measured,predicted));seq.append(v)
        Y.append(np.vstack(([a for a,b0 in values],[b0 for a,b0 in values])))
        records.append(score[np.r_[0:4,16:28]])
        tapes.append([cmd[25:],wire])
    A=np.stack(Y);D=np.stack(tapes);full=np.stack(records)
    res=(A[:,0]-A[0,0])*np.r_[39/64,21/26,39/64,21/26,np.full(12,39./64)]
    err=float(abs(full*full-full[0]*full[0]-res).max())
    J=local(dict(v=base,y=sim(base)["y"]),z,past)
    plain=2.*J[0][np.r_[0:4,6:18],None]*J[1][np.r_[0:4,6:18],12:60]
    return A,D,plain,dict(h=h,r=r,sub=b,clip=clipped,check=max(diff),power=err,calls=count*5,virtual=count*5)
def work(h,r,b,out):
    a,u,g,record=row(h,r,b)
    assert record["check"]<1.e-8 and record["power"]<1.e-7,record
    J=(a[1:49]-a[49:])/(2.*EPS)
    values=J.transpose(1,2,0)
    np.savez(out/"values.npz",g=values,tangent=g,cmd=u)
    result(record)
def compare(out):
    q=[];a=[];p=[];commands=[]
    for h,r,b in conditions():
        f=dep(name(h,r,b))
        with np.load(f/"values.npz")as t:q.append(t["g"]);a.append(t["tangent"]);commands.append(t["cmd"])
        p.append(json.loads((f/"result.json").read_text()))
    G=np.stack(q);s=np.stack(a)
    assert G.shape==(12,8,16,48)
    rows=[];diagnostic=[]
    for label,J in [*zip(LABELS,G.transpose(1,0,2,3)),("tangent",s)]:
        for i,col in enumerate(DIMS):
            u=J[:,i];v=G[:,0,i]
            norm=lambda x:np.linalg.norm(x,axis=-1)
            cos=(u*v).sum(-1)/np.maximum(norm(u)*norm(v),1.e-20)
            rel=norm(u-v)/np.maximum(norm(v),1.e-20)
            rows.append(dict(method=label,variable=col,n=12,cosine=cos.mean(),minimum=cos.min(),maximum=cos.max(),
                    relative=rel.mean(),scale=(norm(u)/np.maximum(norm(v),1.e-20)).mean()))
            if col=="I5":
                for z,(h,r,b)in enumerate(conditions()):
                    diagnostic.append(dict(method=label,history=h,future=r,sub=b,cosine=cos[z],relative=rel[z]))
    U=np.stack(commands)
    B=U[:,:,1]-U[:,:,0]
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    d=U[:,1:49]-U[:,49:]
    export(out/"orientation.csv",rows);export(out/"fifth.csv",diagnostic)
    result(dict(root=R,parent=I,labels=LABELS,physical=sum(v["calls"]for v in p),virtual=sum(v["virtual"]for v in p),
           max_gap=max(v["check"]for v in p),power=max(v["power"]for v in p),clips=sum(v["clip"]for v in p),
           command_common_rad=rms(B[:,0]),directional_gap_rad=rms(d[:,:,0]-d[:,:,1])*.5,
           actual_directional_rad=rms(d[:,:,0])*.5,virtual_directional_rad=rms(d[:,:,1])*.5))
def plan():
    q={name(h,r,b):Task("mx_wscross.py",("run",h,r,b),files=BASE+(
         DIR/"worecourse"/name(h,r,b)/"done.json",))for h,r,b in conditions()}
    q["summary"]=Task("mx_wscross.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":compare(out)
    else:work(*map(int,sys.argv[2:]),out)
