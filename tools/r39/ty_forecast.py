"""P1 fixed actuation and P2 causal control, with an extra gain change on a common prefix."""
from ty_belief import *
from mx_core import clip_command
from tm_program import score
from tn_solver import positions
from dx_fast import CELLS
CUT=18;SWITCH=24;STOP=48;N=STOP-SWITCH;H=50
POLICY=("hold","positive","negative","feedback","damping")
MECH=(.85,1.15)
def action(d,t,method,seen,older,previous):
    assert SWITCH<=t<STOP
    base=d.cmd[t]
    if method=="hold":inc=np.zeros(6)
    elif method in ("positive","negative"):
        r=(t-SWITCH)/float(N-1)
        direction=np.array([.8,-.7,.65,.5,-.95,.4])
        amp=.0012*(1. if method=="positive" else -1.)
        inc=amp*np.cos(3.*np.pi*r)*direction
    elif method=="feedback":inc=np.clip(.20*(d.ref[t-1]-seen),-.0012,.0012)
    elif method=="damping":
        impulse=(d.ref[t-1]-d.ref[t-2])-(seen-older)
        inc=np.clip(.18*impulse,-.0012,.0012)
    else:raise KeyError(method)
    return clip_command(base+inc,previous,d.q,.12,.025)[0]
def coefficients(co):
    n=len(co)
    assert co.shape==(n,CELLS)
    x=co[:,6:].reshape(n,2,28,48)
    t=x[:,0,:,47]
    assert abs(x[:,1,:,47]).max()<1.e-8
    K=np.zeros((n,6,6));a,b=np.triu_indices(6)
    K[:,a,b]=K[:,b,a]=t[:,7:]
    return (co[:,:6],t[:,1:7],K)
def load_z(v,mass,f):
    # Second derivative of nominal payload attachment height at each actual sample point.
    x,g,K=f
    q=v[:,12:18];w=v[:,18:24];a=v[:,64:70]
    delta=q-x
    grad=g+np.einsum("tij,tj->ti",K,delta)
    acc=(grad*a).sum(1)+np.einsum("ti,tij,tj->t",w,K,w)
    return mass*(9.81+acc)
def extract(v,wire,sim=None):
    tick=v[::50]
    if sim is None:
        torque=tick[:,32:38];load=-tick[:,89];tip=tick[:,44:47]
        signed=v[:,np.r_[24:30,32:38]];envelope=v[:,59:71]
    else:
        mass,f=sim
        torque=tick[:,42:48];load=load_z(tick,mass,f);tip=tick[:,60:63]
        signed=v[:,np.r_[24:30,42:48]];envelope=v[:,48:60]
    a=np.column_stack((wire,tick[:,12:30],torque,load,tip))
    assert a.shape==(24,34)
    return a,np.r_[np.sqrt((signed*signed).mean(0)),envelope.max(0)]
def predict(d,co,pack,order=POLICY):
    # Advance only from the decision state through the already committed actions.
    p,start=pack
    before=forecast_native(p,co[CUT:SWITCH],schedule_open(d.cmd[CUT:SWITCH]),0,
            initial=start,refresh=3,traces=True)
    ahead=co[SWITCH:]
    data=before["tr"][::50,12:18]
    world=before["snap"];base=[x.copy() for x in world]
    f=coefficients(ahead)
    allv=[];alll=[]
    for m in MECH:
        par=p.copy();par[30:36]*=m
        ys=[];cost=[]
        for k in order:
            seen=data[-1];older=data[-2]
            last=world[1].copy();state=world
            if k in POLICY[:3]:
                u=[]
                for t in range(SWITCH,STOP):
                    last=action(d,t,k,None,None,last);u.append(last)
                wire=np.stack(u)
                out=forecast_native(par,ahead,schedule_open(wire),0,initial=state,refresh=3,traces=True)
                trace=out["tr"]
                assert abs(out["U"]-wire).max()<1.e-11
            else:
                chunks=[];u=[]
                for t in range(SWITCH,STOP):
                    last=action(d,t,k,seen,older,last)
                    u.append(last)
                    older,seen=seen,state[0][12:18].copy()
                    out=forecast_native(par,co[t:t+1],schedule_open(last[None]),0,initial=state,refresh=3,traces=True)
                    assert abs(out["U"][0]-last).max()<1.e-11
                    state=out["snap"];chunks.append(out["tr"])
                wire=np.stack(u);trace=np.concatenate(chunks)
            x,y=extract(trace,wire,(par[108],f))
            ys.append(x);cost.append(y)
            assert all(np.array_equal(x,b)for x,b in zip(world,base))
        allv.append(ys);alll.append(cost)
    z=np.array(allv)
    # No possible future condition can change the pre-action state.
    assert abs(z[:,:,0,6:30]-z[0,0,0,6:30]).max()<1.e-10
    return z,np.array(alll)
def execute(r,i,h,den,rep,d,group="dev"):
    tr,pr,g=material(r,i,"brake",h,group)
    arm=system(tr,pr,r,i,den)
    tape=np.repeat(d.cmd[:SWITCH],50,0)
    early=arm.step(tape[:100],tr.e[:100]);arm.args[0][30:36]*=g
    mid=arm.step(tape[100:],tr.e[100:1200]);fixed=np.vstack((early,mid))
    eta=noise(r,i,48,rep,after=15)
    obs=fixed[::50,np.r_[12:18,24:30]]+eta[:SWITCH]
    np.testing.assert_array_equal(obs[:CUT+1],d.obs)
    root=arm.state();nom=arm.args[0][30:36].copy();Y=[];B=[];outcomes=[]
    for m in MECH:
        arm.args[0][30:36]=nom*m
        ys=[];bs=[];cs=[]
        for k in POLICY:
            arm.restore(root)
            older,seen=obs[-2,:6],obs[-1,:6]
            last=d.cmd[SWITCH-1]
            seq=[];record=[]
            for t in range(SWITCH,STOP):
                last=action(d,t,k,seen,older,last)
                older,seen=seen,arm.x[12:18].copy()+eta[t,:6]
                seq.append(last)
                record.append(arm.step(last,tr.e[50*t:50*t+50]))
            trace=np.concatenate(record)
            y,b=extract(trace,np.stack(seq))
            ys.append(y);bs.append(b)
            cs.append(score(tr,np.concatenate([fixed,trace]),np.zeros(48))[:-1])
        Y.append(ys);B.append(bs);outcomes.append(cs)
    y=np.array(Y)
    assert abs(y[:,:,0,6:]-y[0,0,0,6:]).max()<1.e-10
    assert not abs(y[0,:3,:,:6]-y[1,:3,:,:6]).max()
    assert np.array_equal(y[0,0,:,:6],d.cmd[SWITCH:])
    return y,np.asarray(B),np.asarray(outcomes)
