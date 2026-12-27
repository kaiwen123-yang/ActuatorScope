"""Change only the time profile of the stiffness and backlash switch; integrate at all RK4 stages."""
from base39 import *
import ctypes as ct
from functools import lru_cache
import fcntl
import subprocess as sp
import coupling39 as old
from coupling39 import u,KINDS,SPEC,REPS,replay,sim,profile
import delayed_run39 as policy

ROOT=OUT/"ramp"
for f in ("kernel","roll","report","first"):
    (ROOT/f).mkdir(exist_ok=True,parents=True)
WIDTH=(0,5,20,60)
TAGS=("loop2","loop6")
R=ROOT/"report"
PROOF=R/"ramp_numeric.json"


def code(kind):
    raw=u.code(kind)
    def replace(a,b):
        nonlocal raw
        assert raw.count(a)==1,(a,raw.count(a))
        raw=raw.replace(a,b)
    replace("void integrate38(int n,int len,int k0,int sub,int dense,",
            "void ramp39(int n,int len,int k0,int sub,int dense,int duration,")
    replace("int k,int sub,double *y,double *cost)const{",
            "int k,int sub,int span,double k0,double b0,double *y,double *cost)const{")
    replace("obj.frame(x,prev,u[at],k,sub,wave+at*10,dense?cost+at*6:nullptr)",
            "obj.frame(x,prev,u[at],k,sub,duration,p[1],p[2],wave+at*10,dense?cost+at*6:nullptr)")
    replace("auto point=[&](double weight){","""auto at_time=[&](double ms){
    Model obj=*this;
    if(span>0 && k>=change){
      double age=20.*(k-change)+ms;
      if(age<span){
        double h=age/span;
        obj.k=k0+h*(this->k-k0);
        obj.b=b0+h*(this->b-b0);
      }
    }
    return obj;
 };
 auto point=[&](double weight,double ms){""")
    replace("double s=mesh(x);","double s=at_time(ms).mesh(x);")
    replace("if(cost)point(.5);","if(cost)point(.5,0.);")
    replace("S a=rhs(x,u,inertia),b1=rhs(x.plus(a,.5*dt),u,inertia);",
            """double now=m+double(t)/sub,mid=m+(t+.5)/sub,finish=m+(t+1.)/sub;
 S a=at_time(now).rhs(x,u,inertia),b1=at_time(mid).rhs(x.plus(a,.5*dt),u,inertia);""")
    replace("S c1=rhs(x.plus(b1,.5*dt),u,inertia),d=rhs(x.plus(c1,dt),u,inertia);",
            "S c1=at_time(mid).rhs(x.plus(b1,.5*dt),u,inertia),d=at_time(finish).rhs(x.plus(c1,dt),u,inertia);")
    replace("if(cost)point((m==19&&t==sub-1)?.5:1.);","if(cost)point((m==19&&t==sub-1)?.5:1.,finish);")
    replace("y[4]=mesh(x);","y[4]=at_time(20.).mesh(x);")
    return raw


def source():
    return {**old.origin(),**policy.signature(),**signed(__file__,u.__file__),
          "transitions":{q:hashlib.sha256(code(q).encode()).hexdigest()for q in KINDS}}


@lru_cache(None)
def kernel(kind):
    text=code(kind)
    file=ROOT/"kernel"/("ramp_"+hashlib.sha256(text.encode()).hexdigest()[:24]+".so")
    with (ROOT/"kernel/mutex").open("a")as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not file.exists():
            tmp=file.with_suffix(".part")
            sp.run(["g++","-O3","-fPIC","-std=c++17","-fopenmp","-ffp-contract=off","-shared",
                "-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(file)
    obj=ct.CDLL(str(file)).ramp39
    obj.argtypes=[ct.c_int]*6+[ct.c_void_p]*8
    obj.restype=None
    return obj


def simulate(kind,width,z,command,initial,previous,start,sub=4):
    n,k=command.shape
    assert n>0 and k>0 and z.shape==(n,31)and initial.shape==(n,10)and previous.shape==(n,)
    assert width in WIDTH and sub in (4,8)
    args=[np.ascontiguousarray(a,"d")for a in (z,initial,previous,command)]
    values=[np.empty((n,10)),np.empty((n,k,10)),np.empty((n,k,6)),np.empty((n,k,10))]
    kernel(kind)(n,k,start,sub,1,width,*[a.ctypes.data for a in args+values])
    assert all(np.isfinite(v).all()for v in values)
    return values


def execute(kind,width,v,h,offset,start,initial,sub=4):
    x,last,sensed=initial
    memory=np.zeros(len(last))
    frames=[]
    packets=[]
    for j in range(offset.shape[1]):
        k=start+j
        sent,memory=policy.laws.reference_action(policy.laws.CONTINUE,sensed,v["ref"][:,k].astype("d"),
                       memory,last,offset[:,j])
        assert abs(sent).max()<=.1500001 and abs(sent-last).max()<=.0470001
        x,y,g,_=simulate(kind,width,h["z"],sent[:,None],x,last,160+k,sub)
        frames.append(np.column_stack((sent,y[:,0,:6],g[:,0])))
        last=sent
        sensed=u.basic.ref.receive(y[:,0],h["noise"][:,k])
        packets.append(sensed)
    return np.stack(frames,1),np.stack(packets,1),(x,last,sensed)


def cost(trace,v,h):
    ref=v["ref"][:,:20].astype("d")
    a=sim.costs(trace[:,None],ref,h["past"])[:,0]
    b=old.audit.recompute(trace,h["past"],ref)
    np.testing.assert_allclose(a,b,atol=1.e-9,rtol=0.)
    np.testing.assert_array_equal(a[:,11],trace[:,:,9].max(1))
    np.testing.assert_array_equal(a[:,9],trace[:,:,7].max(1))
    return a


def numeric():
    details=[]
    checked=0
    for k in TAGS:
        all_v=old.data(k)
        all_h=old.data(k,True)
        baseline=old.get(k,"dev")
        active=old.get(k,"main")
        for j,kind in enumerate(KINDS):
            z=all_h["z"][j]
            high=active["cost"][j,:,:,11]-baseline["cost"][j,:,:,11]
            top=np.unravel_index(high.argmax(),high.shape)
            who=np.r_[np.arange(48),top[1]]
            q=np.full(len(who),int(top[0]))
            v={key:y[j,who]for key,y in all_v.items()}
            h={key:y[j,who]for key,y in all_h.items()}
            if top[0]:
                h["noise"]=old.repeat_noise(k,int(top[0]))[who]
            x=h["x"]
            plan=active["applied"][j,q,who]
            command=active["command"][j,q,who]
            prior=v["cmd"][:,-1]
            standard=u.simulate(kind,z[who],command,x,prior,160,4,True,True)
            for length in WIDTH:
                a=simulate(kind,length,z[who],command,x,prior,160)
                alt=simulate(kind,length,z[who],command,x,prior,160,8)
                obs=policy.older.score.start(v,h)
                trace=execute(kind,length,v,h,plan,0,obs)[0]
                actual=cost(trace,v,h)
                assert abs(a[3][:,-1]-a[0]).max()==0.
                if length==0:
                    for x1,x2 in zip(a,standard,strict=True):
                        np.testing.assert_array_equal(x1,x2)
                    np.testing.assert_array_equal(trace[:,:,0],command)
                    np.testing.assert_allclose(actual,active["cost"][j,q,who],atol=1.e-9,rtol=0.)
                first=u.basic.ref.receive(a[1],h["noise"][:,:20])
                initial=u.basic.ref.receive(standard[1],h["noise"][:,:20])
                before=(np.arange(20)[None]+160<z[who,16,None])
                np.testing.assert_array_equal(first[before],initial[before])
                np.testing.assert_array_equal(a[1][before],standard[1][before])
                # A continuous ramp starts at precisely the previous stiffness and gap.
                if length:
                    delta=z[who,16].astype(int)-160
                    valid=np.flatnonzero((delta>0)&(delta<20))
                    assert (a[2][valid,delta[valid],2]+1.e-10>=abs(a[1][valid,delta[valid]-1,4])).all()
                    checked+=len(valid)
                details.append(dict(tag=k,program=kind,width_ms=length,rows=len(who),
                   shaft_grid_Nm=float(abs(a[2][...,2].max(1)-alt[2][...,2].max(1)).max()),
                   current_grid_A=float(abs(a[2][...,0].max(1)-alt[2][...,0].max(1)).max()),
                   angle_rad=float(abs(a[1][...,3]-alt[1][...,3]).max())))
    assert len(details)==32
    write(PROOF,dict(source=source(),checks=checked,records=details))
    print(checked,max(x["shaft_grid_Nm"]for x in details),flush=True)


if __name__=="__main__":
    numeric()
