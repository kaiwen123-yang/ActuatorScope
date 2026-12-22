"""AS-R36B six-port free-space plant. No bus/device calls. Synthetic actuator quantities in SI."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import mujoco as mj
import p11_arm_sim as rig
import sys

ROOT=RUN/"er/six"
ROOT.mkdir(exist_ok=True,parents=True)
# Output-referred synthetic inertias, spring and motor parameters. Not a hardware data sheet.
JROT=np.array([.022,.022,.015,.005,.005,.003])
K=np.array([480.,610.,420.,100.,130.,65.])
D=np.array([2.5,3.,1.8,.32,.5,.16])
BA=np.array([.10,.12,.09,.025,.03,.015])
KT=np.array([1.20,1.45,1.08,.44,.48,.36])
KP=np.array([84.,130.,90.,13.,14.,9.])
KD=np.array([3.6,6.3,4.5,.55,.65,.32])
RATE=np.array([450.,400.,500.,600.,550.,650.])
BETA=np.array([4.,4.,3.,2.,2.,1.])
CAP=np.array([12.,21.,14.,4.,4.,3.])
IMAX=CAP/KT
DELAY_MS=np.array([2,3,2,1,2,1])
POINT=rig.TCP+np.array([.035,0.,0.])
LOADS=(0.,.30)

@lru_cache(None)
def robot(mass):
    check(mj.__version__=="3.3.0","MuJoCo version")
    model=rig.model(rig.assets(DATA/"h",False),mass)
    np.testing.assert_allclose(model.dof_armature,JROT)
    model.dof_armature[:]=0.  # motor inertia appears only in the rotor differential equations
    return model

def sample(seed,i):
    rng=np.random.default_rng([seed,i])
    q=rng.uniform([-.45,.25,-.95,-.46,-.65,-.45],[.45,.82,-.28,.46,-.10,.45])
    v=rng.normal(size=3)
    force=v/np.linalg.norm(v)*rng.uniform(5.,16.)
    correction=np.stack([rng.uniform(-.18,.18,6),rng.uniform(-.3,.3,6)])
    return q,force,correction

def terms(model,data,q,w):
    data.qpos[:]=q;data.qvel[:]=w
    mj.mj_forward(model,data)
    origin=data.body("link6")
    tip=origin.xpos+origin.xmat.reshape(3,3)@POINT
    jac=np.zeros((3,6));mass=np.empty((6,6))
    mj.mj_jac(model,data,jac,None,tip,model.body("link6").id)
    mj.mj_fullM(model,mass,data.qM)
    return mass,data.qfrc_bias.copy(),data.qfrc_passive.copy(),jac,tip

class Plant:
    def __init__(self,mass,q,delta,diagonal=False):
        self.model=robot(mass)
        self.data=mj.MjData(self.model)
        self.q0=q.copy();self.diagonal=diagonal
        self.p=KP*(1+delta[0]);self.d=D*(1+delta[1])
        check(np.min(self.d)>0 and np.min(self.p)>0,"parameters")
        self.mass0,self.gravity,_,self.jac0,self.tip0=terms(self.model,self.data,q,np.zeros(6))
        self.a0=q+self.gravity/K
        check((abs(self.gravity)<CAP).all(),"initial capacity")
        self.initial=np.array([self.a0,np.zeros(6),q,np.zeros(6),self.gravity/KT])

    def rhs(self,x,ref,force):
        a,v,q,w,current=x
        M,bias,passive,jac,tip=terms(self.model,self.data,q,w)
        tau=K*(a-q)+self.d*(v-w)
        request=self.gravity+self.p*(self.a0+ref-self.q0-a)-KD*v
        desired=np.minimum(np.maximum(request,-CAP),CAP)/KT
        di=RATE*(desired-current)-BETA*v
        rotor=(KT*current-BA*v-tau)/JROT
        moment=tau+jac.T@force+passive-bias
        acc=moment/M.diagonal() if self.diagonal else np.linalg.solve(M,moment)
        return np.array([v,rotor,w,acc,di]),tau,request,tip

    def trajectory(self,reference,force,sub=2):
        # reference and force are exogenous 1 ms streams. State ordering [a,v,q,w,i].
        n=len(reference)
        check(reference.shape==(n,6) and force.shape==(n,3),"input grid")
        h=.001/sub
        cmd=np.vstack([self.q0,reference])
        idx=np.maximum(np.arange(1,n+1)[:,None]-DELAY_MS,0)
        delayed=cmd[idx,np.arange(6)]
        trace=np.empty((n,6,6));pos=np.empty((n,3));raw=np.empty((n,6))
        x=self.initial.copy()
        for j in range(n):
            for k in range(sub):
                dx,tau,u,tip=self.rhs(x,delayed[j],force[j])
                if k==0:
                    trace[j,:5]=x;trace[j,5]=tau;pos[j]=tip;raw[j]=u
                dx2,_,_,_=self.rhs(x+.5*h*dx,delayed[j],force[j])
                x+=h*dx2
        check(np.isfinite(trace).all() and np.isfinite(x).all(),"divergence")
        return trace,pos,raw,x

def exercise(i):
    q,F,param=sample(367101,i)
    results=[]
    for load in LOADS:
        p=Plant(load,q,param)
        state=p.initial.copy()
        dx,*_=p.rhs(state,q,np.zeros(3))
        check(np.max(abs(dx))<1e-8,"equilibrium")
        eig=np.linalg.eigvalsh(p.mass0)
        check(eig.min()>0,"positive inertia")
        # Virtual work, signs, and motion at all six coordinates
        rng=np.random.default_rng([367109,i])
        state+=rng.normal(size=(5,6))*np.array([.002,.2,.001,.3,.1])[:,None]
        R,bias,passive,jac,_=terms(p.model,p.data,state[2],state[3])
        dz,tau,_,_=p.rhs(state,q,F)
        np.testing.assert_allclose(R@dz[3]+bias-passive-tau,jac.T@F,atol=1e-10)
        np.testing.assert_allclose(JROT*dz[1]+BA*state[1]-KT*state[4],-tau,atol=1e-10)
        rel=state[1]-state[3]
        balance=tau@rel-(K*(state[0]-state[2]))@rel-(p.d*rel)@rel
        check(abs(balance)<1e-10,"spring power")
        tiny=1e-6
        fk=lambda z:terms(p.model,p.data,z,state[3])[4]
        velocity=(fk(state[2]+tiny*state[3])-fk(state[2]-tiny*state[3]))/(2*tiny)
        power=abs(F@velocity-(jac.T@F)@state[3])
        check(power<1e-7,"force mapping")
        # Paired command applied only to one joint, no external force; exact same delayed prefix.
        axis=i%6
        cmd=np.tile(q,(180,1));cmd[30:70,axis]+=.02
        ext=np.zeros((180,3))
        tr,pos,raw,x=p.trajectory(cmd,ext)
        np.testing.assert_allclose(tr[:30+DELAY_MS[axis]+1,:5],np.broadcast_to(p.initial,tr[:30+DELAY_MS[axis]+1,:5].shape),atol=1e-9)
        neigh=np.arange(6)!=axis
        change=np.abs(tr[:,2]-q).max(0)*1000
        amps=np.abs(tr[:,4]-p.initial[4]).max(0)*1000
        # Same actions and coefficients: keep Jacobian and bias, replace M with diag(M).
        diag=Plant(load,q,param,True).trajectory(cmd,ext)[0]
        def discrepancy(a,b):
            return np.abs(a[:,[2,4,5]]-b[:,[2,4,5]]).max((0,2))*[1000,1000,1]
        no_cross=discrepancy(tr,diag)
        cmd[60:]+=rng.normal(0,.005,6)
        ext[50:130]=F
        fine=p.trajectory(cmd,ext,4)[0]
        coarse=p.trajectory(cmd,ext,2)[0]
        tight=p.trajectory(cmd,ext,8)[0]
        results.append(np.r_[eig.min(),power,abs(balance),change[neigh].max(),amps[neigh].max(),
                             no_cross,discrepancy(coarse,tight),discrepancy(fine,tight),change,amps])
    return np.array(results)

def main():
    verify()
    rig.verify_physics(rig.assets(DATA/"h",False),RUN/"tmp")
    n=6 if "smoke" in sys.argv else 96
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",14))) as ex:
        v=np.stack(list(ex.map(exercise,range(n))))
    check(v.shape==(n,2,26) and np.isfinite(v).all(),"checks")
    if n==6:print(v[:,:,:14].max((0,1)));return
    save(ROOT/"check.npz",x=v,code=np.array(sha(Path(__file__))))
    rows={}
    for j,name in enumerate(("free","payload")):
        a=v[:,j]
        rows[name]=dict(min_eigenvalue=float(a[:,0].min()),max_work_error=float(a[:,1].max()),
          max_power_error=float(a[:,2].max()),median_neighbor=np.median(a[:,3:5],0).tolist(),
          median_diagonal_error=np.median(a[:,5:8],0).tolist(),
          max_dt_half_vs_eighth=a[:,8:11].max(0).tolist(),max_dt_quarter_vs_eighth=a[:,11:14].max(0).tolist(),
          neighbor_above_0p01_mrad=int((a[:,3]>.01).sum()),
          joint_position_mrad=np.stack([a[k::6,14:20].mean(0) for k in range(6)]).tolist(),
          current_change_mA=np.stack([a[k::6,20:].mean(0) for k in range(6)]).tolist())
    report("e21",parents=n,seed=367101,metrics=rows,units=["mrad","mA","Nm"],mujoco=mj.__version__,urdf=rig.REV)
if __name__=="__main__":main()
