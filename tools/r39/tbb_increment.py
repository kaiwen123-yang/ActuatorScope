"""Remove the unknown constant load with within-contact differences at two lags."""
from tz_pad import PadBelief,torch,nn,np,unpack,apply_balance
from tz_pad import dataset as regular
from mx_tzdata import DIR,verify,COUNT,GROUP,tag
KIND=("incremental","physical","learned","direct","coupled","uncross","slope","hard")
def dataset(limit=COUNT):
    values=regular(True,limit)
    idx=torch.arange(limit)
    base=(idx//16)%2
    blocks=[]
    for j in range(0,limit,GROUP):
        with np.load(verify(DIR/"tba"/tag(j))/"load.npz")as f:
            np.testing.assert_allclose(f["k"]*.001,values["label"][j:j+GROUP].numpy(),rtol=1.e-6)
            blocks.append({k:f[k]for k in ("x","prior","physics","y")})
    for k in ("x","prior","physics","y"):
        early=torch.from_numpy(np.concatenate([a.pop(k)for a in blocks]))
        values[k]=torch.stack((values[k][idx,base],early),1)
    return values
class Window(PadBelief):
    def __init__(self,name,scale):
        assert name in KIND
        super().__init__("physical",scale)
        self.kind=name
    def forward(self,x,p,g,k,cache=None):
        h,base,cmd=unpack(x,p,g)
        def standard(v,n):
            return ((v-getattr(self,"n_"+n+"0")[k,None])/getattr(self,"n_"+n+"1")[k,None]).clamp(-12.,12.)
        obs=self.net(standard(h,"h"))
        v,hn=self.memory(obs,None if cache is None else cache[0])
        layer=torch.cat([obs,v],-1);raw=self.output(layer)
        z=raw[...,:22]*self.n_res1[k,None]+self.n_res0[k,None]
        z=apply_balance(x,g,z+base,raw[...,22:].sigmoid())
        a=self.material(layer)
        net=z[...,14];J=g[...,60:66];vz=(J*z[...,:6]).sum(-1)
        d=(-x[...,82]*1000.+.35*a[...,0].tanh()).clamp(-.8,12.)
        b=net+5.*vz
        grade=(.1+.9*a[...,1].sigmoid())*(d>.15)
        pairs=torch.stack([d,b,grade],-1)
        previous=torch.nn.functional.pad(pairs,(0,0,3,0)) if cache is None else torch.cat((cache[2],pairs),1)
        raw_m=[]
        for lag in (1,3):
            rel=previous[:,3-lag:-lag]
            D=d-rel[...,0];B=b-rel[...,1]
            # B-kD = change in the opposing load with a minus sign, plus measurement and model errors.
            residual=B-.895*D
            w=grade*rel[...,2]/(1.+(residual/.14).square())
            raw_m.append(torch.stack([w*D*D,w*D*B],-1))
        moments=(raw_m[0]+raw_m[1]).cumsum(1)
        if cache is not None:moments=moments+cache[1]
        analytic=((.10*.895+moments[...,1])/(.10+moments[...,0])).clamp(.45,1.40)
        estimate=.45+.95*a[...,2].sigmoid()
        gain=a[...,3].sigmoid()
        K=analytic if self.kind=="slope" else analytic*gain+estimate*(1.-gain)
        F=(d>0.).to(d.dtype)*torch.relu(K*d-5.*vz)
        mix=a[...,4].sigmoid()
        if self.kind=="hard":mix=mix*0.+1.
        pressure=F*mix+z[...,15]*(1.-mix)
        z=torch.cat([z[...,:15],pressure[...,None],z[...,16:]],-1)
        update=self.rate(torch.cat((layer,standard(z-base,"res"),standard(cmd,"cmd")),-1))
        pred=torch.cat((z[...,:16],x[...,14:26]),-1)+update*self.n_rate1[k,None]+self.n_rate0[k,None]
        return z,pred,(hn,moments[:,-1:],previous[:,-3:]),self.sign(layer).squeeze(-1),K,analytic,mix
def build(k,norm):
    return PadBelief(k,norm)if k in ("physical","direct","coupled","learned")else Window(k,norm)
