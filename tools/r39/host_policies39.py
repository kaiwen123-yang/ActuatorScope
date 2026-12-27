"""Single-history execution for K's learned selection and Q's intervention timing. CPU, simulation only."""
from base39 import *
import torch as t
import host_motor39 as host
import early_features39 as stress
import early_gate39 as router
import early_run39 as timing
import admission39 as decision
import admission_policy39 as selection
import arrival_predict39 as pricing
import alias_model39 as forecasts
from host_motor39 import tensor,base
from device39 import laws,search
from online39 import permission


def source():
    return {**host.source(),**timing.source(),**selection.source(),**signed(__file__)}


def pricing_ensemble(mode):
    ensemble=[]
    for s in SEEDS:
        f,_,r=decision.files(mode,s)
        assert read(decision.LOCK)["receipts"][f.stem]==sha(r)and read(r)["weight"]==sha(f)
        state=t.load(f,map_location="cpu",weights_only=True)
        net=decision.build()
        net.load_state_dict(state["model"])
        ensemble.append((net.eval(),state["center"],state["scale"]))
    return ensemble


def route_ensemble(mode):
    result=[]
    for s in SEEDS:
        f,r=router.files(mode,s)
        assert read(r)["output"]==sha(f)
        state=t.load(f,map_location="cpu",weights_only=True)
        net=router.net(len(state["center"]))
        net.load_state_dict(state["weights"])
        result.append((net.eval(),state["center"].numpy(),state["unit"].numpy()))
    return result


class LearnedPolicy:
    def __init__(self,kind,seed):
        host.setup()
        self.core=base.fetch("joint",seed,"cpu")
        self.actuator=host.load_actor(kind,seed,2)
        self.readout=pricing_ensemble(kind)
        self.threshold=read(selection.SELECT)["methods"][kind]["threshold"]
        self.menu=pricing.legacy.labels.menu()
        self.options=tensor(self.menu[None])
        self.mode=kind

    @t.inference_mode()
    def observe(self,cmd,packet,calibration):
        self.stream=host.History(self.core,cmd[:156],packet[:156],calibration)
        self.stream.extend(cmd[156:160],packet[156:160])
        self.first=self.stream.read(np.zeros(20))
        self.initial=self.actuator.infer(self.first)
        self.stream.extend(cmd[160:164],packet[160:164])

    @t.inference_mode()
    def plan(self,u,y,goal):
        self.stream.extend(u,y)
        proposal=self.stream.read(goal)
        observed=tensor(np.column_stack((self.stream.cmd[160:],self.stream.packet[160:]))[None])
        state=self.actuator.assimilate(self.initial,self.actuator.infer(proposal),
               self.first[3],self.first[4],observed)
        branch=self.actuator.simulate(state,proposal[3],proposal[4],proposal[5],self.options)
        z,h,w,p,_,rho,fast=state
        cost,delta=forecasts.point_cost(branch,proposal[5],w)
        index,valid=pricing.legacy.select(delta)
        extra=pricing.summaries(branch,proposal[5],w)
        # K trains complete pairs and triples of cuts. A query here uses exactly one row.
        signal=proposal[6][...,[0,1,2,3,4,5,6,7,20]].reshape(1,-1)
        header=t.cat([signal,proposal[5]],-1).expand(15,-1)
        state0=t.cat([proposal[0],fast,(p[:,0]*rho)[:,None],p[:,:1],rho[:,None],w],-1)
        current=t.cat([header,self.options[0,2:],state0.expand(15,-1),cost[0,2:],
                delta[0,2:],extra[0,2:]],-1)
        assert current.shape==(15,246)
        score=[]
        for net,center,scale in self.readout:
            values=net(((current-center)/scale).clamp(-8.,8.))
            score.append(t.stack((2.*values[:,1],values[:,2].sigmoid()),1).numpy())
        output=np.mean(score,axis=0,dtype="d").astype("f")
        ok=(output[:,1].astype("d")<=self.threshold)&(output[:,0]>.01)
        choice=2+int(np.where(ok,output[:,0],0.).argmax())if ok.any()else 0
        path=(branch[:,choice]*w[:,:,None,None]).sum(1)[0]
        return dict(choice=choice,signed=int(index[0]),admissible=int(valid.sum()),
                    plan=self.menu[choice].copy(),shaft=path[:,5].numpy(),current=path[:,6].numpy(),
                    angle=path[:,4].numpy(),external=float(p[0,0]*rho[0]),position=float(fast[0,2]),
                    score=output,weights=w.numpy()[0])


def physical_pressure(central,prior,rx,ref,actions,model):
    options=stress.modify(central)
    phases=t.cat((central[:,None],options.repeat(1,3,1)),1)
    onset=t.tensor([99]+[q for q in stress.ONSET for _ in stress.CHANGES])
    z=central[:,None,None].expand(1,4,28,-1)
    x=z[...,:8]
    theta=z[...,8:]
    y=rx[:,None,None].expand(1,4,28,3)
    last=prior[:,None,None].expand(1,4,28)
    integral=t.zeros_like(last)
    coeff=laws.config((laws.CONTINUE,),"cpu")[0]
    rows=[]
    void=t.zeros(1,4,28,1)
    for tick in range(20):
        if tick in stress.ONSET:
            theta=t.where(onset[None,None,:,None]==tick,phases[:,None,:,8:],theta)
        command,integral=laws.action(y,ref[:,None,None,tick],integral,last,coeff,actions[:,:,None,tick])
        model_in=t.cat((x,theta,void),-1)
        out=host.step(model_in,model_in,last,command)
        x=out[...,11:]
        y=(out[...,1:4]/model.resolution).round()*model.resolution
        last=command
        rows.append(out[...,:11])
    c=base.metrics(t.stack(rows,3),ref)
    delta=c[:,1:]-c[:,:1]
    delta[...,0]*=-1.
    return delta


class FirstPolicy:
    def __init__(self,seed,mode):
        host.setup()
        assert mode in ("local","stress")
        self.core=base.fetch("joint",seed,"cpu")
        self.mode=mode
        self.readout=route_ensemble(mode)
        choice=read(timing.SELECTION)["selectors"][mode]
        assert choice["meets"] and choice["tier"]>=0
        self.threshold=read(router.GATE)["levels"][mode][choice["tier"]]

    def observe(self,commands,sensors,calibration):
        self.stream=host.History(self.core,commands,sensors,calibration)

    @t.inference_mode()
    def plan(self,commands,sensors,goal):
        self.stream.extend(commands,sensors)
        dev=self.stream.core
        net=self.core
        p,z,context=dev.state
        center=(p[...,None]*z).sum(1)
        candidates=t.cat((center[:,None],z),1)
        last=dev.last
        packet=dev.measured
        initial=t.zeros(1,20)
        basis=search.basis(20,1,initial)
        left=search.first(initial,basis,1)
        ref=tensor(host.check_array(goal,(20,))[None])
        fst=host.history.run(candidates,last,left,packet,ref)
        right=search.second("mean_dir",fst[:,:,:1],p.new_ones((1,1)),ref,initial,basis,1)
        path=t.cat((fst,host.history.run(candidates,last,right,packet,ref)),1)
        menu=t.cat([left,right],1)
        deltas=base.changes(base.metrics(path[:,:,0],ref))
        risk=net.assess(dev.state,path,ref,menu)[1][:,:,0].sigmoid()
        choices=[]
        for code in stress.FAST:
            safe=permission(deltas.numpy(),risk.numpy(),code)
            g=np.where(safe,deltas.numpy()[:,:,0],-np.inf)
            g[:,0]=0.
            choices.append(int(g.argmax()))
        actions=menu[:,[0,*choices]]
        estimated=deltas[:,choices]
        chance=risk[:,choices]
        spread=(((z-center[:,None]).square()*p[...,None]).sum(1)+1.e-12).sqrt()
        unit=t.cat([net.units,net.device_units])
        visible=t.cat(((center/unit).asinh(),(spread/unit).asinh(),p,packet/t.tensor([.08,3.,1.7]),
              last[:,None]/.08,ref/.08,actions[:,1:,:10].flatten(1)/.02,
              (estimated/net.effect_unit).asinh().flatten(1),chance,1.*(t.tensor(choices)[None]!=0)),1)
        if self.mode=="local":
            extras=t.zeros(1,372)
            difference=0.
        else:
            pressure=physical_pressure(center,last,packet,ref,actions,net)
            difference=float(abs(pressure[:,:,0]-estimated).max())
            assert difference<3.e-5
            extras=stress.stress_features(pressure)
        observed=t.cat((visible,extras),1).numpy().astype("d")
        assert observed.shape==(1,527)
        out=[]
        for f,avg,sd in self.readout:
            raw=f(tensor(np.clip((observed-avg)/sd,-8.,8.)))[0]
            out.append((2.*raw[:3].numpy().astype("d"),raw[3:].sigmoid().numpy().astype("d")))
        gain,penalty=(np.mean(rows,0)for rows in zip(*out,strict=True))
        merit=np.where((np.array(choices)!=0)&(gain>.01),gain/(.03+penalty),0.)
        use=int(merit.argmax())+1 if merit.max()>self.threshold else 0
        return dict(selected=use,choice=choices[use-1]if use else 0,
              program=timing.SCHEDULE[use],plan=actions[0,use].numpy(),scores=merit,pressure_difference=difference,
              visible=visible.numpy(),pressure=extras.numpy(),picks=choices)
