"""One offline 20Hz simulated stream. No CAN, arm, or hardware interface.

A chooses a preparation from allowed start geometry. B reads the first 18 packets.
C uses that result to select a continuation; low-level updates always read their own q,i.
"""
from mx_joint import *
from mx_flow import verify_graph,write
from time import perf_counter_ns
from copy import deepcopy

def initialize():
    setup(SEEDS[0])
    roots=[verify(DIR/"offset"/f"run{i}") for i in range(0,N_ID,PART)]
    cost=np.concatenate([np.load(p/"results.npz")["values"] for p in roots])
    # Target is the old hypothetical mean RMS across the two release outcomes.
    cost=cost[:,:,:,:,3,:,:,FIELDS.index("full")].mean(-1).reshape(N_ID,6,4,2)
    bank=np.load(verify(DIR/"offset/lock")/"estimated.npz")
    channel=columns(bank["structured"].reshape(N_ID,6,4,2))
    qfit=np.stack([plant.sample(TEST_ID,i)[0]for i in range(N_ID)])
    nets=[]
    for seed in SEEDS:
        ck=torch.load(verify(DIR/"offset"/f"structured_{seed}")/"origin.pt",
                      map_location="cpu",weights_only=True)
        model=Origin("structured",torch.zeros((2,18,27)),torch.zeros((2,6)))
        model.load_state_dict(ck["model"],strict=True)
        nets.append(model.eval())
    return qfit,cost,channel,nets

class Offline:
    """Return simulated joint references, in radians. Do not use to operate a device."""
    def __init__(self,q0,weights):
        qfit,cost,channel,self.net=weights
        self.geo=Geometry(np.array(q0,copy=True))
        g=self.geo
        scale=np.array([.45,.57,.67,.92,.55,.9])
        ids=np.argsort(np.sum(((qfit-g.q0)/scale)**2,axis=1))[:NJ]
        self.value=cost[ids].mean(0)
        expected=np.einsum("mpg,gpc->mpc",channel[ids].mean(0),self.value)
        choice=expected.argmin(-1)
        total=np.take_along_axis(self.value,choice[:,:,None],axis=2).mean(0)
        self.prep=int(np.argmin(total[:,0]))
        self.step=g.inv[:,2]/900.+COMPLIANCE*g.J0[2]
        self.wave=PREF+AMPS[self.prep]*SHAPE
        self.t=0;self.history=[];self.last=g.q0.copy()
        self.control=None
        self.I=0.
    def seal(self):
        z=np.array(self.history)[None]
        assert z.shape==(1,18,27)
        x,q,a=[torch.as_tensor(v,dtype=torch.float32) for v in (z,self.geo.q0[None],(algebra(z)-LOC)/SCALE)]
        pred=np.stack([net(x,q,a)[1].numpy()[0]*SCALE+LOC for net in self.net]).mean(0)
        self.k,self.H=pred.clip([450.,.1],[1450.,1.9])
        self.W=self.H;self.estimate=np.array([self.k,self.H])
        self.control=int((columns(self.estimate)@self.value[:,self.prep]).argmin())
        g=self.geo
        self.ref=g.q0-g.inv[:,2]*((2.-self.H)/self.k)
        _,b,_,J,_=g.terms(self.ref)
        self.slope=J[2]
        self.extra=b-g.g0
    @torch.inference_mode()
    def consume(self,t,q,amps):
        if t!=self.t:raise ValueError("duplicate or skipped observation")
        if q.shape!=(6,) or amps.shape!=(6,) or not (np.isfinite(q).all() and np.isfinite(amps).all()):
            raise ValueError("unusable telemetry")
        g=self.geo
        _,b,_,J,p=g.terms(q)
        depth=g.p0[2]-p[2]
        net=J[2]@(b-plant.KT*amps)/(J[2]@J[2]+1.e-6)
        if t<START:
            self.history.append(np.r_[q-g.q0,amps-g.g0/plant.KT,self.last-g.q0,depth,net,J[2],self.wave[t]])
            raw=g.q0-self.step*self.wave[t]
            f=np.nan
            if t+50==START:self.seal()
        else:
            f=max(0.,self.H+self.k*depth)
            if self.control:self.W=.72*self.W+.28*np.clip(f-net,0.,10.)
            self.I=np.clip(self.I+.70*(f-2.),-6.,6.)
            raw=self.ref+COMPLIANCE*(self.extra+self.slope*(self.W-2.+self.I))
        self.last,hit=clip_command(raw,self.last,g.q0)
        self.t+=50
        return self.last.copy(),hit,f

    def snapshot(self):
        return {k:deepcopy(v) for k,v in self.__dict__.items() if k not in ("net","geo")}

    def resume(self,x):
        self.__dict__.update(deepcopy(x))

def exercise(i,side,suffix,weights,measure=True):
    k=conditions(i)
    tr=object_trial(TEST,i,k,OFFSETS[side],("carry","handover")[suffix])
    n=noise(TEST,i)
    sim=tr.arm();ticks=[];h=[];cmd=[];z=[];count=0
    t0=perf_counter_ns();p=Offline(tr.q0,weights)
    init=(perf_counter_ns()-t0)*1.e-6
    for j in range(76):
        mark=50*j;pos=sim.x[12:18]+n[j,:6];amps=sim.x[24:30]+n[j,6:]
        if j in (8,17,18,47,55) and measure and i%16==0:backup=p.snapshot()
        s=perf_counter_ns()
        u,hit,f=p.consume(mark,pos,amps)
        ticks.append((perf_counter_ns()-s)*1.e-6)
        if j in (8,17,18,47,55) and measure and i%16==0:
            other=Offline(tr.q0,weights);other.resume(backup)
            b,flag,value=other.consume(mark,pos,amps)
            np.testing.assert_array_equal(b,u)
            assert hit==flag
            try:p.consume(mark,pos,amps)
            except ValueError:pass
            else:raise AssertionError("duplicate packet accepted")
        cmd.append(u);count+=hit
        if j>=18:h.append([f,p.W])
        z.append(sim.step(u,tr.e[mark:mark+50]))
    row=metrics(np.concatenate(z),np.array(h),count,p.k,p.H,(k,OFFSETS[side]))
    return row,p,np.stack(cmd),np.array(ticks),init

def run(out):
    weights=initialize()
    # Setup and warmup are distinct from measured single-stream latency.
    for i in (0,3):exercise(i,0,0,weights,False)
    lock=np.load(verify(DIR/"joint/lock")/"policy.npz")
    examples=[];timings=[];inits=[];deltas=[];errors=[];counts=[]
    # Interleave the two alternatives within a parent while retaining strict order per stream.
    for i in np.random.default_rng(39340).permutation(NTEST):
        i=int(i)
        with np.load(verify(DIR/f"joint/a{i//8*8}",False)/"outcomes.npz")as f:ref=f["y"][i%8]
        for side in range(2):
            for s in range(2):
                y,p,cmd,t,ini=exercise(i,side,s,weights)
                if s==0:prev=cmd
                else:np.testing.assert_array_equal(prev[:48],cmd[:48])
                j=p.prep;c=p.control
                assert j==lock["action"][i,2,1] and c==lock["choices"][i,side,j,2,1]
                est=lock["estimate"][i,side,j,3]
                delta=abs(p.estimate-est)
                diff=abs(y-ref[side,j,3,c,s])
                assert delta[0]<.01 and delta[1]<.0001
                timings.append(t);inits.append(ini);deltas.append(delta);errors.append(diff);counts.append([i,side,s])
                examples.append(y)
        if i%20==0:print("trials",len(timings),flush=True)
    err=np.array(errors);z=np.array(timings)
    assert np.isfinite(z).all() and np.isfinite(err).all()
    # Keep all disagreements, including threshold-sensitive occupancy and count fields.
    save(out/"timing.npz",step=z,initial=np.array(inits),rows=np.array(counts),
         estimates=np.array(deltas),metrics=err,values=np.array(examples))
    make=lambda a:dict(n=a.size,p50_ms=np.percentile(a,50),p95_ms=np.percentile(a,95),
         p99_ms=np.percentile(a,99),max_ms=a.max(),over50=int(np.sum(a>50.)))
    summary=dict(parents=NTEST,profiles=len(z),when="CPU, batch 1, 1 thread, exclusive of loading and simulation",
        init=make(np.array(inits)),first_17=make(z[:,:17]),transition=make(z[:,17]),steady=make(z[:,18:]),
        all_ticks=make(z),max_k=max(np.array(deltas)[:,0]),max_H=max(np.array(deltas)[:,1]),
        max_delta_by_metric={k:float(v)for k,v in zip(FIELDS[:15],err.max(0)[:15])},
        decisions_disagree=0,duplicate_checks=len(range(0,NTEST,16))*4*5,
        saved_mean_N=float(np.mean(np.array(examples)[:,2])))
    result(summary)
    print(summary)
def plan():
    verify_graph("joint",True)
    files=FILES_J+("mx_joint.py","mx_offset.py",DIR/"joint/lock/done.json",
                 DIR/"joint/summary/done.json")
    return {"stream":Task("mx_stream.py",(),files=files)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
