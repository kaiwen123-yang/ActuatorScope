"""Estimate the state once per packet. Forward-plan with an identified model only.
The planner interface accepts no plant object, post-cut samples or actual drive label.
"""
import time
import numpy as np
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from mx_jxcal import ROLES,CAL_FILES
from jx_state import StateStep,J_SEEDS,id_j,setup
from dx_duocpu import Predictor
from dx_switch import PilotSwitch,select_shift
from dx_replan import adapted_shift,positions_for
from dx_surfacepath import envelope_fit,estimate_law
from dx_surrogate import new_kernel
from dx_multinoise import stack_mn,FD_RATIOS,MN_FILES
from dx_directional import make_direction
from dx_hnoise import draw_scenarios,with_noise,linearise,motion_scales,qualifies,replay_horizon
from mx_flow import DIR,verify

CTRL_FILES=tuple(dict.fromkeys(CAL_FILES+MN_FILES+("mx_jxcal.py","mx_jxcal2.py","jx_control.py",
                      DIR/"jxcal2/summary/done.json")))
DESIGN_NOISE=4020029
HYPOTHESES=(0.,-.16,.16)
STYLES=("nominal","mean","stack","stack_nominal")
EDIT_START=25

def load_control(roles,seed=42101):
    setup(seed)
    wires={};kernels={}
    for m in roles:
        if m=="linear":wires[m]=dict(np.load(verify(DIR/"dxoctfit/ridge_split")/"packet.npz"))
        elif m!="local":wires[m]=dict(np.load(verify(DIR/"jxfit"/id_j(m,seed))/"wire.npz"))
        coef=np.load(verify(DIR/"jxcal2"/m)/"params.npz")["effects"]
        kernels[m]=new_kernel(tuple(coef))
    with np.load(verify(DIR/"jxcal2/sensor")/"detector.npz")as data:
        detector=tuple(data[k]for k in ("center","scale","coef"))
        rate=float(data["rate"])
    return wires,kernels,detector,rate

class ReadLaw:
    def __init__(self,role,wires):
        self.role=role;self.bias=0.
        if role=="linear":self.net=Predictor("ridge_split",{"ridge_split":wires[role]})
        elif role!="local":self.net=StateStep(role,wires[role])
    def step(self,d):
        local=float(d["aux"][23])
        if self.role=="local":return local,local
        if self.role=="linear":f=float(self.net.forward(d)[0][0])
        else:f=float(self.net.read(d)[0][0])
        self.bias=.8*self.bias+.2*(f-local)
        return f,local+max(0.,self.bias)

class CausalArm(PilotSwitch):
    def __init__(self,q,geo,tape,z,j,role,wires,pulse=False,planning=True):
        super().__init__(q,geo,tape,z,j,({},{}),pulse,role="local",geometry=planning)
        self.sensor=ReadLaw(role,wires)
    def predict(self):
        p=self.ctrl.pi;r=self.ref
        assert p.step==20 and len(self.reports)==20
        mat=envelope_fit(r["nominal"],np.asarray(self.positions),np.asarray(self.rates),np.asarray(self.reports),"observer_pair")
        # This is a private copy of the controller's virtual device, not the real joint state.
        obs=SimpleNamespace(device=self.obs.filter.obs.device.o)
        sensor=SimpleNamespace(filter=SimpleNamespace(obs=obs))
        packet=dict(start=20,ref=r,mass=p.mass,preview=p.preview.copy(),I=p.integral,last=p.last.copy(),
                  next=p.committed.copy(),co=self.context_table(),geometry=self.geom,sensor=sensor,coef=self.coef.copy(),mode=self.j)
        m=estimate_law(packet,mat["model"])
        offset=self.ctrl.offset[20:].copy()
        m["plan"][1:,:6]+=positions_for(offset[1:],self.ctrl.adjust)
        if self.pulse:m["plan"][1,:6]+=self.tap[1]
        # Detach arrays used by the worker before the next packet can arrive.
        m["inputs"]=tuple(v.copy(order="C")for v in m["inputs"])
        return m,offset,float(self.ctrl.adjust)
    def infer(self,weights):
        return int(select_shift(self.evidence()[...,:52],weights))

def candidates(origin,kernel,rate,gain,seed=DESIGN_NOISE):
    world=adapted_shift(*origin,kernel,gain,rate)
    return [with_noise(world,v)for v in draw_scenarios(44,seed=seed,count=1)]

def offer(models,styles=STYLES):
    # Same 48 coefficients, scales and eight admissible amplitudes as the privileged diagnosis.
    begin=time.perf_counter()
    nominal=[linearise(m)for m in models]
    assert len(nominal)==3
    G=[q["G"]for q in nominal]
    col=motion_scales(dict(y=nominal[0]["output"]))
    ready=time.perf_counter()
    directions={};results={};details={}
    for style in styles:
        stem=style.split("_")[0]
        if stem not in directions:
            if stem=="nominal":d=make_direction(G[0],col)
            elif stem=="mean":d=make_direction(np.mean(G,0),col)
            elif stem=="stack":d=stack_mn(G,col)
            else:raise ValueError(style)
            directions[stem]=models[0]["basis"]@d.reshape(8,6)
        direction=directions[stem]
        n=1 if style in ("nominal","stack_nominal")else 3
        winner=np.zeros_like(direction);best=0.;scale=0.;calls=0
        before=time.perf_counter()
        if np.max(abs(direction))>1.e-10:
            for alpha in FD_RATIOS:
                move=alpha*direction
                lower=np.inf
                for item in nominal[:n]:
                    v=replay_horizon(item["estimate"],move)["y"]
                    calls+=1
                    if not qualifies(v,item["output"]):break
                    lower=min(lower,float(item["output"][1]-v[1]))
                else:
                    if lower>best:best=lower;scale=alpha;winner=move
        assert not np.any(winner[:5])and np.isfinite(winner).all()
        results[style]=winner
        details[style]=np.array([np.max(abs(direction)),best,scale,calls,1000.*(ready-begin),1000.*(time.perf_counter()-before)])
    return results,details

def compute_bank(origin,kernel,rate,styles=STYLES,pool=None):
    def generate(g):return offer(candidates(origin,kernel,rate,g),styles)
    t=time.perf_counter()
    results=list(map(generate,HYPOTHESES)if pool is None else pool.map(generate,HYPOTHESES))
    a=np.array([[q[0][key]for key in styles]for q in results])
    diag=np.array([[q[1][key]for key in styles]for q in results])
    finish=time.perf_counter()
    return a,diag,finish,1000.*(finish-t)
