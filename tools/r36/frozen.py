"""Frozen H weights: ablations of the memory path, stratified by actual peak location."""
from common import *
import torch as t
import longrun as lr
import pilot,roll
from itertools import product
from evidence import CI
import sys

OUTD=RUN/"dr/frozen"
OUTD.mkdir(exist_ok=True)
KIND=("plain","signed")
ARMS=("T5","T6","Ktime")
INTERV=("intact","zero","reverse","no_current_trend","last_input")
def observe(x,mode):
    if mode in ("last_input","no_current_trend"):
        x=x.clone()
        x[:,:,:,3]=x[:,:,-1:,3].clone()
        x[...,4]=0
        if mode=="last_input":
            x[...,1]=x[:,:,-1:,1].clone()
            x[...,0]=0;x[...,2]=0;x[...,5]=0
    return x

@t.inference_mode()
def replay(net,head,batch,ix,scales,mode):
    x,d,y=lr.label(batch,ix)
    sx,su,sy=scales
    steps=[]
    for du in d.unbind(1):
        u=t.stack([du+x[:,:,-1,1],du,x[:,:,-1,3],t.full_like(du,.05)],-1)
        obs=observe(x,mode)
        alpha=pilot.odds(obs)[0]
        if net.variant=="plain":alpha=t.full_like(alpha,1/12)
        if mode=="zero":alpha=t.zeros_like(alpha)
        if mode=="reverse":alpha=alpha.flip(-1)
        n,j,ticks,_=x.shape
        h=net.layers(net.inp((obs/sx[:,None]).clamp(-12,12).flatten(0,1))+net.tpos).view(n,j,ticks,-1)
        mem=(h*alpha[...,None]).sum(2)
        z=net.act(t.cat([h[:,:,-1]+net.write(mem),(u/su).clamp(-12,12)],-1))
        pred=head(z)*sy
        steps.append(t.stack([pred[...,0],u[...,2]+pred[...,1]],-1))
        x=roll.advance(x,u,pred)
    return t.stack(steps,1),y

def summarize(pred,y,rec):
    err=abs(pred-y).mean((1,2))
    peak=y[...,1].abs().amax((1,2));est=pred[...,1].abs().amax((1,2))
    a=t.stack([err[:,0]*1000,err[:,1]*1000,(peak-est).abs()*1000,(peak-est).clamp_min(0)*1000],1)
    return t.stack([a[rec==j].mean(0) for j in range(12)]).cpu().numpy(),a.cpu().numpy()

def run(s):
    verify();pilot.seed_all(s);t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.15)
    test=pilot.sample("H_validation");train=pilot.sample("H_train")
    ix=t.tensor(roll.select(),device="cuda")
    rec=test[-1][ix[:,0]]
    gates=pilot.odds(test[0][ix[:,0]])[0].abs().sum(-1)
    target=lr.label(test,ix)[2]
    peakaxis=target[...,1].abs().amax(1).argmax(1)
    gate=gates[t.arange(len(rec)),peakaxis]
    for n in (1,8):
        for variant,arm in product(KIND,ARMS):
            f=lr.name(variant,s,arm,n)
            check(sha(f)==json.loads((lr.DEST/f"manifest_{n}.json").read_text())[f.stem],"receipt")
            b=t.load(f,map_location="cpu",weights_only=True);cfg=b["sig"]
            net=pilot.Shared(variant).cuda();head=pilot.Head(6).cuda()
            st,_=lr.source(variant,s,arm,False)
            net.load_state_dict(st);head.load_state_dict(b["head"])
            net.eval();head.eval()
            ids=t.tensor(cfg["records"],device="cuda")
            scale=pilot.scales(train,t.nonzero(t.isin(train[3],ids)).flatten())
            rows=[];blocks=[]
            for mode in INTERV:
                pred,y=replay(net,head,test,ix,scale,mode)
                file,block=summarize(pred,y,rec)
                if mode=="intact":
                    np.testing.assert_allclose(file,np.array(b["values"])[-1]*[1,1000,1000,1000],rtol=4e-5,atol=3e-5)
                rows.append(file);blocks.append(block)
            save(OUTD/(f.stem+".npz"),scores=np.stack(rows),blocks=np.stack(blocks),gate=gate.cpu().numpy(),
                 axis=peakaxis.cpu().numpy(),rec=rec.cpu().numpy(),sig=np.array(sha(Path(__file__))))
            print(f.stem,flush=True)

def score():
    full={}
    for n in (1,8):
        groups={}
        for m,a in product(KIND,ARMS):
            files=[np.load(OUTD/(lr.name(m,s,a,n).stem+".npz")) for s in SEEDS]
            check(all(v["sig"].item()==sha(Path(__file__)) for v in files),"code")
            v=np.stack([f["scores"] for f in files])
            z=np.stack([f["blocks"] for f in files]).mean(0)
            groups[m+"_"+a]=dict(changes={key:CI(v[:,j]-v[:,0]) for j,key in enumerate(INTERV) if j})
            if a=="T6":
                for mask,key in [(files[0]["gate"]==0,"silent"),(files[0]["gate"]>0,"active")]:
                    groups[m+"_"+a][key]=dict(count=int(mask.sum()),baseline=z[0,mask].mean(0).tolist(),zero=z[1,mask].mean(0).tolist())
        full[str(12*n)]=groups
    report("d6",results=full,models=36,blocks=367,peak_axis_count=np.bincount(files[0]["axis"],minlength=6).tolist())
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
