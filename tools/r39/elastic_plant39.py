"""Offline development plant with a passive load attached at an unknown request boundary."""
from base39 import *
import ctypes as ct
import subprocess as sp
import fcntl
from functools import lru_cache
import phase_data39 as phase
from phase_data39 import bank,d,u
from phase_screen39 import sim,laws37,independent

ROOT=OUT/"elastic"
for name in ("kernel","screen","report","roots","prefix","future","prior","model","choice","proof","score"):
    (ROOT/name).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
MASS=np.array([.25,.25,.125,.125,.25])
CACHED=np.array([0,1,2,2,2])
STIFF=(1.,6.5)
PULSE=phase.pulse("lead")
BASIS=("large","lead")
LABELS=(*sim.COST_NAMES,"external_error_Nm","combined_mrad")
STATIC=[Path(q.__file__)for q in (d,phase,u,sim,laws37,bank,independent)]


def code(kind,shift=False):
    c=u.basic.replace_once
    a=u.code(kind)
    # The parameter named external holds the spring stiffness, not a constant moment.
    spring="external*x.q"
    if shift:
        spring+="*(1.+.3*tanh(x.q/.08)*tanh(x.q/.08))"
    term=spring+("+.014"if shift else"+.010")+"*sqrt(external)*x.w"
    a=c(a,"*slip-external)/inertia","*slip-("+term+"))/inertia")
    return c(a,"void integrate38(","void elastic39(")


def source():
    return {**phase.source(),**signed(__file__,*STATIC),
          "load_programs":{f"{kind}_{shift}":hashlib.sha256(code(kind,shift).encode()).hexdigest()
                           for kind in u.KINDS for shift in (False,True)}}


@lru_cache(None)
def kernel(kind,shift):
    assert kind in u.KINDS
    text=code(kind,shift)
    lib=ROOT/"kernel"/("truth_"+hashlib.sha256(text.encode()).hexdigest()[:24]+".so")
    with (lib.parent/"rk.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(".part")
            sp.run(["g++","-O3","-fPIC","-std=c++17","-fopenmp","-ffp-contract=off",
                    "-shared","-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).elastic39
    f.restype=None
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*8
    return f


def evolve(kind,z,commands,x,prev,start,sub=4,shift=False):
    n,h=commands.shape
    assert z.shape==(n,31)and x.shape==(n,10)and prev.shape==(n,)
    assert sub in (4,8)and (z[:,23]>=0).all()
    args=[np.ascontiguousarray(a,"d")for a in (z,x,prev,commands)]
    end,y,g,state=np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6)),np.empty((n,h,10))
    kernel(kind,shift)(n,h,start,sub,1,*[v.ctypes.data for v in args+[end,y,g,state]])
    assert np.isfinite(y).all()and np.isfinite(g).all()and np.isfinite(state).all()
    np.testing.assert_array_equal(state[:,-1],end)
    np.testing.assert_array_equal(state[...,2],y[...,3])
    np.testing.assert_array_equal(state[...,3],y[...,8])
    return end,y,g,state


def external(k,q,w,shift):
    if shift:
        return k*q*(1.+.3*np.tanh(q/.08)**2)+.014*np.sqrt(k)*w
    return k*q+.010*np.sqrt(k)*w


def parameters(k,h,shift=False):
    n=len(h["x"])
    rng=np.random.default_rng([396210,d.SPEC[k][0]])
    stiffness=np.column_stack([rng.uniform(.4,1.6,n),rng.uniform(5.,8.,n)])
    z=h["z"][-1 if shift else 0,:,0]
    item=np.repeat(z[:,None],5,1)
    item[...,15]=item[...,0]
    item[...,16]=[160,160,168,168,5000]
    item[...,:4,23]=stiffness[:,[0,1,0,1]]
    item[...,4,23]=0.
    return item


def schedule(goal,kind):
    assert kind in BASIS and goal.ndim==3 and goal.shape[1:]==(2,20)
    if kind=="lead":
        return phase.candidate(goal,"lead")
    j=np.arange(20)
    out=[np.zeros_like(goal)]
    for lead in bank.LEADS:
        x=np.minimum(j+lead,19.)
        a=x.astype(int)
        moving=(1.-x+a)*goal[:,:,a]+(x-a)*goal[:,:,(a+1).clip(max=19)]
        for k in (-.48,-.32,-.16,0.):
            v=(moving-goal)+k*goal
            v[:,:,0]=0.
            out.append(v.clip(-.04,.04))
    q=np.stack(out,2).astype("f")
    assert not q[...,0].any()and not q[:,:,0].any()
    np.testing.assert_array_equal(q[:,0],-q[:,1])
    return q


def prepare(kind,z,v,h,sub=4,shift=False):
    n=len(z)
    i,p,w=np.indices((n,7,3)).reshape(3,-1)
    params=z[i,w]
    commands=PULSE[p]
    last=v["cmd"][i,-1]
    assert abs(np.diff(commands,axis=1,prepend=last[:,None])).max()<=.0470001
    end,y,g,state=evolve(kind,params,commands,h["x"][i],last,160,sub,shift)
    recv=u.basic.ref.receive(y,h["noise"][i,:8])
    K=np.where(w<2,params[:,23],0.)[:,None]
    moment=external(K,state[...,2],state[...,3],shift)
    tape=np.concatenate([commands[...,None],y[...,:6],g],-1)
    first=dict(sensor=recv,end=end,body=tape,external=moment)
    result={k:a.reshape(n,7,3,*a.shape[1:])for k,a in first.items()}
    one=result["body"][:,:,:,0]
    np.testing.assert_array_equal(one,np.broadcast_to(one[:,:1],one.shape))
    assert not result["external"][:,:,2].any()
    return result


def suffix(kind,z,v,h,first,menu="large",sub=4,shift=False,store=False):
    n=len(z)
    i,p,t,w,j=np.indices((n,7,2,5,17)).reshape(5,-1)
    params=z[i,w]
    earlier=CACHED[w]
    x=first["end"][i,p,earlier]
    packet=first["sensor"][i,p,earlier,-1]
    prefix=first["body"][i,p,earlier]
    start=first["external"][i,p,earlier]
    last=prefix[:,-1,0]
    assert not last.any()
    targets=v["options"][i,t]
    actions=schedule(v["options"],menu)[i,t,j]
    eps=h["noise"][i,8:]
    rows=[]
    moments=[]
    law=laws37.CONTINUE
    assert law.integral==law.current==0.
    for k in range(20):
        cmd,_=laws37.reference_action(law,packet,targets[:,k],0.,last,actions[:,k])
        assert abs(cmd).max()<=.1500001 and abs(cmd-last).max()<=.0470001
        x,y,g,_=evolve(kind,params,cmd[:,None],x,last,168+k,sub,shift)
        packet=u.basic.ref.receive(y[:,0],eps[:,k])
        rows.append(np.column_stack([cmd,y[:,0,:6],g[:,0]]))
        moments.append(external(params[:,23],x[:,2],x[:,3],shift))
        last=cmd
    future=np.stack(rows,1)
    tau=np.concatenate([start,np.column_stack(moments)],1)
    tape=np.concatenate([prefix,future],1)
    goal=np.column_stack([np.zeros_like(start),targets])
    past=h["past"][i]
    prices=sim.costs(tape[:,None],goal,past)[:,0]
    np.testing.assert_allclose(prices,independent.recompute(tape,past,goal),rtol=0.,atol=1.e-9)
    ext=np.sqrt(np.mean((tau-1.5*goal)**2,1))
    joint=np.hypot(prices[:,0],200.*ext)
    direct=1000.*np.sqrt(np.mean((tape[...,4]-goal)**2+.04*(tau-1.5*goal)**2,1))
    np.testing.assert_allclose(joint,direct,rtol=0.,atol=1.e-10)
    shape=(n,7,2,5,17)
    price=np.column_stack((prices,ext,joint)).reshape(*shape,len(LABELS))
    order=future[...,0].reshape(*shape,20)
    np.testing.assert_array_equal(order[...,0],np.broadcast_to(order[...,:1,0],order[...,0].shape))
    out=dict(price=price)
    if store:
        signals=np.concatenate([future[...,4:7],tau[:,8:,None]],2).reshape(*shape,20,4)
        out.update(command=order.astype("f"),motion=signals.astype("f"))
    return out


def costs(price,goal):
    assert price.shape[1:]==(7,2,5,17,15)
    change=price-price[:,:1,:,:,:1]
    benefit=-change[...,0 if goal=="angle"else 14]
    hit=(change[...,1:13]>1.e-7).any(-1)
    harm=benefit< -1.e-7
    qualified=np.where(hit,0.,benefit)
    return dict(value=qualified-.5*hit-.5*harm,qualified=qualified,gain=benefit,
         bad=hit,harm=harm,angle=-change[...,0],moment=-change[...,13],combined=-change[...,14])
