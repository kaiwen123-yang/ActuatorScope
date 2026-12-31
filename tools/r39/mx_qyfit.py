"""QY: command discrepancy, two causal decay scales and local joint response."""
from mx_qxfit import (Observer,INIT,STEPS,scales,encode,setup,stats,optimize,nn,torch,np,tensors,
    data,label,project,save,intervals,arrays,Task,DIR,result,verify,Path,os,sys,time,RFILES)
KINDS=("returning","auxiliary","stopgrad","unlabelled")
SOURCE=RFILES+("mx_qxfit.py",)
class Return(Observer):
    def __init__(self,key,s):
        super().__init__(key,s)
        self.cmd=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,6))
        self.ax=nn.GRU(97,32,batch_first=True)
        self.register_buffer("unit_u",torch.from_numpy(s["unit_u"]))
        k=torch.arange(39)
        t=k[:,None]-k[None,:]
        self.register_buffer("kernel",torch.stack([(1.-p)*(p**t.clamp_min(0))*(t>=0)for p in (.25,.80)]))
    def joint(self,v,dv,h,init):
        b,t=h.shape[:2]
        # The label is always absent here. Detach neither history nor the physical preview.
        du=3.*torch.tanh(self.cmd(h)/3.)
        z=du.detach()if self.key=="stopgrad"else du
        if self.key=="auxiliary":z=z*0.
        f=torch.einsum("ptk,bkj->bjtp",self.kernel,z)
        cmd=torch.cat((z.transpose(1,2)[...,None],f),-1)
        a=h[:,None].expand(-1,6,-1,-1)
        local=torch.cat((v[:,:,self.idx].transpose(1,2),dv[:,:,self.idx].transpose(1,2),a,cmd),-1)
        r=self.ax(local.reshape(-1,t,97))[0].reshape(b,6,t,32)
        j=self.readout(torch.cat((a,r),-1)).permute(0,2,3,1)
        y=self.tip(torch.cat((h,r.mean(1)),-1))
        raw=torch.cat((y[:,:,:3],j[:,:,:2].flatten(-2),y[:,:,3:6],j[:,:,2:4].flatten(-2),
                       y[:,:,6:],j[:,:,4:].flatten(-2)),-1)
        return raw,du
    def forward(self,past,anchor,g,x,dx,z):
        ctx,state=self.assimilate(past,anchor)
        init=self.prior(torch.cat((ctx,g.flatten(0,1)),-1)).repeat_interleave(x.shape[2],0)
        v=x.flatten(0,2);dv=dx.flatten(0,2)
        h=self.forecast(torch.cat((v,dv),-1),init[None].contiguous())[0]
        raw,du=self.joint(v,dv,h,init)
        return project(z+self.dev*raw.reshape_as(z)),state,du.reshape(*z.shape[:-1],6)*self.unit_u
    def loss(self,past,anchor,g,x,dx,z,y,truth,u):
        out,state,du=self(past,anchor,g,x,dx,z)
        rho=lambda v:((v.square()+.04).sqrt()-.2).mean()
        err=out-y
        peak=out[...,30:].amax(-2)-y[...,30:].amax(-2)
        d=(err[:,:,1:]-err[:,:,:1])/self.eff
        p=(peak[:,:,1:]-peak[:,:,:1])/self.eff[30:]
        v=(du-u)/self.unit_u
        loss=rho(err/self.dev)+.18*rho(peak/self.dev[30:])+.20*rho((state-truth)/self.unit)
        loss+=.40*rho(d)+.20*rho(p)+.25*rho(d[:,1]-d[:,0])+.12*rho(p[:,1]-p[:,0])
        if self.key!="unlabelled":loss+=.38*rho(v)+.22*rho(v[:,:,1:]-v[:,:,:1])
        return loss
def fit(k,j,out,steps=STEPS):
    setup(j);start=time.perf_counter()
    pilot=steps<100
    d=data("fit",pilot);s=scales(*d)
    tr=arrays("fit","targets",["trace"],pilot)["trace"]
    u=intervals(tr)[...,25:,43:49]-d[3][...,43:49]
    s["unit_u"]=stats(u)[1].clip(.0001)
    inputs=(*encode(*d[:4],s),*d[4:],u)
    model=Return(k,s);log=optimize(model,inputs,steps,16,j)
    model=model.cpu().eval();X=tensors([v[:2]for v in inputs[:-3]],"cpu")
    with torch.no_grad():
        a=model(*X);changed=[v.clone()for v in X]
        for v in changed[3:]:v[...,15:,:]+=1.
        b=model(*changed)
        gap=max(float(abs(a[l][...,:15,:]-b[l][...,:15,:]).max())for l in (0,2))
        assert gap<1.e-6 and all(torch.isfinite(v).all()for v in a)
    info=dict(model=k,seed=j,parents=len(inputs[0]),steps=len(log),prefix_gap=gap,
              last=float(log[-40:,0].mean()),seconds=time.perf_counter()-start,
              memory_MiB=torch.cuda.max_memory_allocated()/1048576)
    if out is not None:
        torch.save(model.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"loss.npz",train=log)
        result(info)
    return info
def load_qy(k,j):
    p=verify(DIR/"qyfit"/label(k,j));s=dict(np.load(p/"spec.npz"));net=Return(k,s)
    net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
    return net.eval(),s
def plan():
    return {label(k,j):Task("mx_qyfit.py",(k,j),files=SOURCE,gpu=8500)for j in INIT for k in KINDS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
