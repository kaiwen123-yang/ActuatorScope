"""Control response across alternative driver explanations, with hidden-state residuals."""
from mx_ofbranch import SETS,read_w,counter,SIG_W
from mx_ofrisk import *
WNET=("drive","recurrent","repeat","raw","plain")
WSEED=(46201,46202,46203)
WFILES=RISK_SIG+SIG_W+("mx_ofbranch.py","mx_ofrisk.py","of_drive.py",DIR/"ofbranch/summary/done.json")
def encoding(d,cut,k):
    x,a,centre=encode(d,cut)
    v=d["counter"]
    if k=="repeat":
        h=np.asarray(d["hyp"]).astype(int)
        v=np.repeat(v[np.arange(len(h)),:,h][:,:,None],3,axis=2)
    # 3 branches x 14 fields. Map energy, incumbent and replacement peaks to common channel scales.
    scale=cut.reshape(2,12).T
    r=scale[:,0];p=scale[:,1]
    s=np.stack([r,p,r,p,r,r,p,p,r,r,p,p,p,p],-1)
    data=np.arcsinh(v/s)
    data[...,4:6]=np.arcsinh(v[...,4:6]/r[:,None]**2)
    data[...,8:10]=np.arcsinh(v[...,8:10]/r[:,None]**2)
    data[...,12:]=v[...,12:]/2200.
    more=data.transpose(0,1,3,2,4).reshape(len(v),v.shape[1],12,42)
    return (*x[:-1],np.concatenate((x[-1],more),-1).astype("f")),a,centre
class Drive(Response):
    def __init__(self,mode):
        super().__init__("gru"if mode=="recurrent"else"joint")
        self.mode=mode
        self.motion[0]=nn.Linear(41+18+33+14+42,100)
    def loss(self,c,b,x,q,f,w,spec,a,centre,prob,y,parts,flip,live):
        logits,amount,z=self(c,b,x,q,f,w,spec,a,centre)
        ce=-(logits.log_softmax(-1)*prob).sum(-1)
        e=y[...,None]-amount[...,None,:]
        quant=torch.maximum(self.tau*e,(self.tau-1.)*e).mean((-1,-2))
        centre_error=nn.functional.smooth_l1_loss(amount[...,1],y.mean(-1),reduction="none")
        # In physical units normalized to each training p90, censored at 12x for raw probes.
        real=y.clamp(-4.56,4.56).sinh()*.25
        guess=amount[...,1].clamp(-4.56,4.56).sinh()*.25
        penalty=((guess[...,None]-real).square()+.025).sqrt().mean(-1)
        penalty=penalty/(1.+.10*real.abs().mean(-1))
        # Couple the median and the direction head without imposing sign certainty at zero.
        prob_est=logits.softmax(-1)
        margin=prob_est[...,3:].sum(-1)-prob_est[...,:2].sum(-1)
        disagree=(-margin*amount[...,1]).relu()
        aux=nn.functional.smooth_l1_loss(z[...,:4],parts,reduction="none").mean((-2,-1))
        sw=nn.functional.binary_cross_entropy_with_logits(z[...,4],flip,reduction="none").mean(-1)
        add=0. if self.mode=="plain"else .20*penalty+.10*disagree
        if self.mode=="raw":add=.48*penalty+.10*disagree
        loss=(ce+.85*quant+.12*centre_error+add).mean((-1,-2))+.17*aux+.06*sw
        return (loss*live).sum()/live.sum().clamp_min(1.)
def fit_w(k,s,out):
    setup(s)
    d=read_w("train");truth=read_w("train",True)
    threshold=level(d,truth)
    ref=json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"]
    np.testing.assert_array_equal(threshold,ref)
    x,a,b=encoding(d,threshold,k)
    st=normal(x);st["cut"]=threshold;net=Drive(k)
    trace=optimize(net,(*apply_norm(x,st),a,b,*goals(d,truth,threshold)),STEPS,10,s)
    save(out/"stats.npz",**st);save(out/"loss.npz",loss=trace)
    torch.save(net.cpu().eval().state_dict(),out/"net.pt")
    result(dict(method=k,seed=s,n=len(d["obs"]),steps=len(trace),loss=float(trace[-40:,0].mean())))
def read_net(k,s):
    p=verify(DIR/"oftrain"/task(k,s));net=Drive(k)
    net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
def predict_w(d,nets):
    cache=encoding(d,nets[0][1]["cut"],nets[0][0].mode)
    res=pack([predict_of(d,*n,cache)for n in nets])
    return {k:v.mean(0)for k,v in res.items()}
