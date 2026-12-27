"""A stateful 50 Hz controller model. Only commands already sent, received packets and intended goals."""
from base39 import *
import torch as t
import torch.nn.functional as F
import joint39 as core
import memory_control38 as prior
import program_control38 as older
import forecast39 as fc
from forecast39 import tensor,LINE
import direction38 as search
from choices39 import invariant
import laws37 as laws
import closed38 as sim

CLOCK=(0,4,8,12)
LIMITS=(.03,.08,.15,.25,.4)
LEARNED=tuple(p+str(round(x*100)).zfill(2) for p in ("strict","review")for x in LIMITS)
RULES=("common","sample","native","guard",*LEARNED)


def nomenclature(code):
    if code in LEARNED:
        return (.01 if code.startswith("review")else 0.),int(code[-2:])*.01
    return 0.,(.15 if code=="guard"else 1.)


def permission(d,risk,code):
    room,bound=nomenclature(code)
    width=4 if code in ("common","sample")else 8
    assert d.shape[-1]>=1+width and code in RULES
    usable=(d[...,0]>.01)&(d[...,1:width+1]<=room+sim.EPS).all(-1)&(risk<=bound)
    usable[:,0]=True
    return usable


class Stream:
    def __init__(self,name,model):
        assert name in LINE
        self.name=name
        self.model=model
        self.count=0
        self.hidden=None
        self.state=None
        self.carried=None
        self.proposal=None
        self.history=None
        if name not in core.METHODS:
            self.baseline=prior.Online(fc.trained(name),model)

    def observe(self,v,check=False):
        assert set(v)<=set(("cmd","packet","fit_score","fit_param","fit_residual","fit_normalized"))
        n,L=v["cmd"].shape
        assert (self.count==0 and L>=48 and L%4==0) or (self.count>0 and L==self.count+4)
        if self.name not in core.METHODS:
            b=self.baseline
            b.consume(v)
            if self.name=="M_average":
                b.state=fc.center(b.state)
            if self.name.startswith("M_"):
                self.state=b.state
            self.count=L
            self.last=tensor(v["cmd"][:,-1])
            self.measured=tensor(v["packet"][:,-1])
            return
        model=self.model
        # Only the actual new block enters the GRU. Keep one extra input for the finite differences.
        if self.count==0:
            x=core.prev.base.features(v)
        else:
            u=v["cmd"][:,-5:].astype("f")/.08
            y=v["packet"][:,-5:].astype("f")/core.prev.base.SCALE[:3]
            xx=np.zeros((n,4,30),"f")
            xx[:,:,0]=u[:,1:]
            xx[:,:,1:4]=y[:,1:]
            xx[:,:,4]=np.diff(u,axis=1)
            xx[:,:,5:8]=np.diff(y,axis=1)
            xx[:,:,8]=u[:,1:]-y[:,1:,0]
            xx[:,:,9]=u[:,:-1]-y[:,1:,0]
            xx[:,:,10]=15.*(xx[:,:,5]-.375*(y[:,1:,1]+y[:,:-1,1]))
            xx[:,:,11]=3.*xx[:,:,7]
            xx[:,:,12:]=self.fit[:,None]
            x=np.clip(xx,-20.,20.).astype("float16")
            if check:
                np.testing.assert_array_equal(x,core.prev.base.features(v)[:,-4:])
        if self.count==0:
            self.fit=x[:,47,12:].copy()
        u=tensor(v["cmd"][:,max(0,self.count-1):])
        y=tensor(v["packet"][:,self.count:])
        feats=t.as_tensor(np.ascontiguousarray(x),device=y.device)
        logits,worlds,context,self.hidden=model.read(feats,y,4,self.hidden)
        start=0 if self.count else 11
        context=context[:,start:]
        drive=model.drive(context).float()
        gate=drive[...,6:].sigmoid()
        raw=model.center0+model.span0*drive[...,:6].tanh()
        theta=t.cat([model.device0[:6]+gate*(raw-model.device0[:6]),gate],-1)
        props=t.cat((worlds[:,start:],theta[:,:,None].expand(-1,-1,6,-1)),-1)
        lp=logits[:,start:].log_softmax(-1)
        if self.name!="neural":
            for j in range(props.size(1)):
                loc=4*(j+start)
                new=props[:,j],lp[:,j]
                if self.carried is None:
                    self.carried=new
                else:
                    old=self.proposal if self.name=="reset" else self.carried
                    q=loc+int(self.count>0)
                    self.carried=model.revise(*old,*new,context[:,j],u[:,q-1],u[:,q:q+4],y[:,loc:loc+4])[:2]
                self.proposal=new
            z,logp=self.carried
        else:
            z,logp=props[:,-1],lp[:,-1]
        self.state=logp.softmax(1),z,context[:,-1]
        self.last=u[:,-1]
        self.measured=y[:,-1]
        self.count=L
        if check:
            state,_,_=fc.initial(self.name,model,v)
            for a,b in zip(state,self.state,strict=True):
                t.testing.assert_close(a,b,rtol=2.e-4,atol=.0005)

    def neural(self,ref,offset,cache=None):
        # With separate 10 and 7 candidate calls, an equal issued prefix in either group has one owner.
        n,k,H=offset.shape
        net=self.model
        prior=self.last[:,None].expand(-1,k)
        packet=self.measured[:,None].expand(-1,k,-1)
        raw=packet
        hidden=net.neural_init(*self.state,self.measured).repeat_interleave(k,0)
        memo=t.zeros_like(prior)
        coeff=laws.config((laws.CONTINUE,)*k,ref.device)
        row=t.arange(n,device=ref.device)[:,None]
        group=t.zeros(n,k,dtype=t.long,device=ref.device)
        saved=[]
        values=[]
        for j in range(H):
            cmd,memo=laws.action(packet,ref[:,j,None],memo,prior,coeff[None],offset[:,:,j])
            hidden,resp=net.neural_advance(hidden,cmd.flatten(),raw.reshape(-1,3))
            extra=net.dense(hidden) if self.name=="neural" else hidden[:,:4].new_zeros(n*k,4)
            state=t.cat((resp,extra,hidden),-1).view(n,k,-1)
            ids,applied,out=group,cmd,state
            if cache is not None:
                g,u,y=cache[j]
                ids,applied,out=t.cat([g,group],1),t.cat([u,cmd],1),t.cat([y,state],1)
            same=(group[:,:,None]==ids[:,None])&(cmd[:,:,None]==applied[:,None])
            owner=same.to(t.int32).argmax(-1)
            chosen=out[row,owner]
            if cache is None:
                saved.append((group,cmd,chosen))
            group=owner
            hidden=chosen[...,10:].reshape(n*k,-1).contiguous()
            raw=chosen[...,:3]
            packet=(raw/net.resolution).round()*net.resolution
            prior=cmd
            point=t.cat([cmd[...,None],chosen[...,:6]],-1)
            if self.name=="neural":
                peak=t.stack((chosen[...,5],chosen[...,4]),-1).abs()+.1*F.softplus(chosen[...,6:8])
                grid=t.stack([peak,peak.square()*chosen[...,8:10].sigmoid()],-1).flatten(-2)
                point=t.cat([point,grid],-1)
            values.append(point)
        return t.stack(values,2)[:,:,None],ref.new_ones((n,1)),saved

    def preview(self,ref,offset,cache=None):
        if self.name in ("neural","M_neural"):
            return self.neural(ref,offset,cache)
        if self.name not in core.METHODS:
            a,w=self.baseline.query(ref,offset)
            return a,w,None
        coeff=laws.config((laws.CONTINUE,)*offset.size(1),ref.device)
        a=self.model.roll(self.state,self.last,self.measured,ref,offset,coeff)
        return a,ref.new_ones(len(ref),1),None

    def panel(self,goal,active,code,heads=None,check=False):
        ref=tensor(goal)
        old=tensor(active)
        basis=search.basis(ref.size(1),1,old)
        before=search.first(old,basis,1)
        y,p,memo=self.preview(ref,before)
        title="stencil"if code=="common"else "mean_dir"
        second=search.second(title,y[:,:,:p.size(1)],p,ref,old,basis,1)
        b,q,_=self.preview(ref,second,memo)
        plans=t.cat((before,second),1)
        path=t.cat((y,b),1)
        if check:
            assert t.equal(p,q) and t.isfinite(path).all()
            assert t.equal(plans[:,:,0],old[:,:1].expand(-1,17))
            invariant(path)
        prices=prior.p.old.summary(path[:,:,:p.size(1)],ref)
        gain=prices[:,:1,:,0]-prices[...,0]
        base=prices[...,1:]-prices[:,:1,:,1:]
        avg=lambda x:(x*p[:,None,:,None]).sum(2)
        d=t.cat([(gain*p[:,None]).sum(2,keepdim=True),avg(base)],-1)
        if path.size(-1)==11:
            raw=core.metrics(path[:,:,:p.size(1)],ref)
            grid=raw[...,5:]-raw[:,:1,:,5:]
            d=t.cat([d,avg(grid)],-1)
        if code=="guard":
            chance=older.chance((plans,gain,base,p,grid,p,path),heads)
        elif code in LEARNED:
            nominal,logits,_=self.model.assess(self.state,path,ref,plans)
            if check:
                t.testing.assert_close(nominal,d,rtol=0.,atol=2.e-6)
            chance=logits[...,0].sigmoid()
        else:
            chance=t.zeros_like(d[...,0])
        return plans,d,chance

    def decide(self,goal,active,code,heads=None,check=False):
        plans,d,chance=self.panel(goal,active,code,heads,check)
        inputs,d,prob=plans.cpu().numpy(),d.cpu().numpy(),chance.cpu().numpy()
        assert np.isfinite(d).all() and np.isfinite(prob).all() and abs(inputs).max()<=.029401
        ok=permission(d,prob,code)
        selector=np.where(ok,d[...,0],-np.inf)
        selector[:,0]=0.
        take=selector.argmax(1)
        a=inputs[np.arange(len(inputs)),take]
        np.testing.assert_array_equal(a[:,0],active[:,0])
        return dict(action=a,plans=inputs,forecast=d,probability=prob,allowed=ok,choice=take)
