"""Read only the 96+12 existing empty-arm PiPER-H development records, no hardware calls."""
from mx_core import *
from mx_flow import Task,dep,result
from arm_stopping39 import Kinematics
from wholearm39 import planned
from scipy.spatial.transform import Rotation
import csv,json,torch
from torch import nn

TAGS=("local","current","mechanics","wrong")
SEEDS=(39241,39242,39243)
PAST=10
AHEAD=4
BATCH=512
STEPS=1280

def prepare(out):
    root=RUN/"data/h"
    folder=root/"dev108"
    manifest=folder/"SHA256SUMS"
    assert sha(manifest)=="a470742b3e67e587d5ee6bbf9c51a4bc34c742e296ba96b84747a61ae49b5198"
    checks={s.split()[1]:s.split()[0]for s in manifest.read_text().splitlines()}
    with (root/"metrics.tsv").open()as fp:families={r["id"]:r["family"]for r in csv.DictReader(fp,delimiter="\t")}
    kin=Kinematics(root)
    cols=[];reports=[]
    for part,n in (("train",96),("validation",12)):
        files=sorted((folder/part).glob("*/command.npz"))
        assert len(files)==n
        for j,path in enumerate(files):
            assert sha(path)==checks[path.relative_to(folder).as_posix()]
            group=families[path.parent.name]
            with np.load(path,allow_pickle=False)as v:
                assert not v["force_valid"].any()
                q=v["q_rad"];goal=v["goal_rad"];amp=v["current_A_sdk"]
                t=v["t_ns"];issued=v["submitted_ns"]
                cuts=np.flatnonzero(np.linalg.norm(np.diff(goal,axis=0),axis=1)>1.e-6)+1
                n0=len(cuts)
                cuts=cuts[(cuts>=PAST)&(cuts+AHEAD<=len(t))]
                ix=cuts[:,None]+np.arange(-PAST,AHEAD)
                delta=np.diff(t[ix],axis=1)
                ok=v["valid"][ix].astype(bool).all(1)&(np.ptp(v["segment"][ix],axis=1)==0)
                ok&=np.all((delta>0)&(delta<=75_000_000),axis=1)
                ok&=(t[cuts-1]<=issued[cuts])&(issued[cuts]<t[cuts])
                ok&=np.all(v["source_ns"][ix[:,:PAST]]<=issued[cuts,None,None],axis=(1,2))
                cuts=cuts[ok];ix=ix[ok]
                reports.append((part,j,group,n0,len(cuts)))
                if not len(cuts):continue
                # Time of future actual telemetry only filters invalid scoring windows.
                # Neither future measurement times nor values feed the rollout.
                z=planned(goal,kin)
                rows=np.concatenate((q[...,None],goal[...,None],amp[...,None],z[:,:,:3]),-1)
                assert np.isfinite(rows).all()
                cols.append((part,j,group,rows[ix].astype("f"),(t[ix[:,PAST:]]-issued[cuts,None])*1.e-6))
    names=sorted(set(c[2]for c in cols if c[0]=="validation"))
    assert len(names)==11 and len(reports)==108
    data=np.concatenate([c[3]for c in cols])
    def expand(fn):return np.concatenate([np.repeat(fn(c),len(c[3]))for c in cols])
    groups=expand(lambda v:names.index(v[2]))
    valid=expand(lambda v:v[0]=="validation")
    record=expand(lambda v:v[1])
    for k in range(11):
        assert len(np.unique(record[valid&(groups==k)]))==1
        assert len(np.unique(record[~valid&(groups!=k)]))==80
    save(out/"field.npz",data=data,groups=groups,valid=valid,record=record,names=np.array(names),
         time=np.concatenate([c[4]for c in cols]))
    result(dict(training=int((~valid).sum()),validation=int(valid.sum()),groups=names,files=len(reports),
                proposed_validation=sum(c[3] for c in reports if c[0]=="validation")))

class Field(nn.Module):
    """Shared recurrent weights and a per-axis identity. Same initialization across input ablations."""
    def __init__(self,tag,x,seed):
        super().__init__()
        self.tag=tag
        p=x[:,:, :,0];g=x[:,:,:,1];i=x[:,:,:,2]
        geom=x[:,:,:,3:]
        self.register_buffer("cm",i.mean((0,1)))
        self.register_buffer("cs",i.std((0,1)).clamp(min=.05))
        self.register_buffer("gm",geom.mean((0,1)))
        self.register_buffer("gs",geom.std((0,1)).clamp(min=1e-5))
        self.register_buffer("es",((p-g)*1000).std((0,1)).clamp(min=.3))
        self.register_buffer("eye",torch.eye(6,device=x.device))
        self.encoder=nn.GRU(18,48,batch_first=True)
        self.cell=nn.GRUCell(18,48)
        self.out=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))

    def features(self,p,g,i,prev_p,prev_g,geom):
        dg=(g-prev_g)*500.
        dq=(p-prev_p)*500.
        di=(i-self.cm)/self.cs
        if self.tag=="local":di=di*0.
        z=(geom-self.gm)/self.gs
        if self.tag in ("local","current"):z=z*0.
        if self.tag=="wrong":z=z.roll(1,-2)
        v=torch.stack([dg,dq,dg.sign(),dq.sign(),(p-g)*1000/self.es,p,di,
                       dg.clamp(-1.,1.),dq.clamp(-1.,1.)],-1)
        return torch.cat([v,z,self.eye.expand(*v.shape[:-2],6,6)],-1).clamp(-8.,8.)

    def forward(self,d):
        # The first command is known. Further plan entries arrive one by one in conditional replay.
        past=d[:,:PAST];n=len(past)
        p,g,i,geom=past[...,0],past[...,1],past[...,2],past[...,3:]
        feat=self.features(p[:,1:],g[:,1:],i[:,1:],p[:,:-1],g[:,:-1],geom[:,1:])
        _,state=self.encoder(feat.transpose(1,2).reshape(n*6,PAST-1,18))
        h=state[0]
        last,p,g,i=p[:,-2],p[:,-1],g[:,-1],i[:,-1]
        out=[]
        for j in range(AHEAD):
            u=d[:,PAST+j,:,1]
            info=self.features(p,u,i,last,g,d[:,PAST+j,:,3:])
            h=self.cell(info.reshape(n*6,18),h)
            y=self.out(h).view(n,6,2)
            pnew=u+self.es*y[:,:,0]*.001
            inew=self.cm+self.cs*y[:,:,1]
            out.append(torch.stack([pnew,inew],-1))
            last,p,g,i=p,pnew,u,inew
        return torch.stack(out,1)

def metric(y,true,time,group,tag,seed):
    kin=Kinematics(RUN/"data/h")
    p,r=kin.xyz(y[:,:,:,0].astype(float).reshape(-1,6))
    pt,rt=kin.xyz(true[:,:,:,0].astype(float).reshape(-1,6))
    pos=np.linalg.norm(p-pt,axis=1).reshape(len(y),4)*1000.
    ang=Rotation.from_matrix(r@rt.transpose(0,2,1)).magnitude().reshape(len(y),4)*1000.
    err=y-true
    rms=lambda a:np.sqrt(np.mean(a*a))
    return [dict(group=str(group),tag=tag,seed=seed,n=len(y),h=j+1,mean_ms=time[:,j].mean(),
        q_mrad=1000*rms(err[:,j,:,0]),i_A=rms(err[:,j,:,1]),tcp_mm=rms(pos[:,j]),
        rot_mrad=rms(ang[:,j]),p95_mm=np.percentile(pos[:,j],95)) for j in (0,3)]

def fit(k,seed,out,small=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a=np.load(dep("data")/"field.npz",allow_pickle=False)
    train=(~a["valid"])&(a["groups"]!=k)
    valid=a["valid"]&(a["groups"]==k)
    assert len(np.unique(a["record"][train]))==80 and train.sum() and valid.sum()
    g=a["names"][k]
    arr=torch.tensor(a["data"],device="cuda")
    x=arr[train];xt=arr[valid]
    steps=8 if small else STEPS
    gen=torch.Generator(device="cuda").manual_seed(seed)
    ids=torch.randint(len(x),(steps,BATCH),device="cuda",generator=gen)
    truth=xt[:,PAST:,:,:][:,:,:,[0,2]].cpu().numpy()
    rows=[]
    for tag in TAGS:
        torch.manual_seed(seed)
        m=Field(tag,x,seed).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001,capturable=True,fused=True)
        idx=torch.empty_like(ids[0])
        def update():
            opt.zero_grad(set_to_none=True)
            batch=x[idx]
            y=m(batch)
            d=y-batch[:,PAST:,:,0:3:2]
            loss=(d[...,0]*1000/m.es).square().mean()+.15*(d[...,1]/m.cs).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
            opt.step()
            return loss.detach()
        graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        logs=[]
        with torch.cuda.stream(stream):
            for i in range(4):
                idx.copy_(ids[i]);logs.append(update())
            with torch.cuda.graph(graph,stream=stream):z=update()
            for i in range(4,steps):
                idx.copy_(ids[i]);graph.replay();logs.append(z.clone())
        torch.cuda.current_stream().wait_stream(stream)
        logs=torch.stack(logs)
        assert torch.isfinite(logs).all() and {int(t["step"].item())for t in opt.state.values()}=={steps}
        with torch.no_grad():
            m.eval();y=m(xt)
            changed=xt.clone();changed[:,PAST:,:,[0,2]]+=10
            assert torch.equal(m(changed),y)
            changed[:,PAST+1:,:,1]-=.02
            assert torch.equal(m(changed)[:,0],y[:,0])
            assert torch.isfinite(y).all()
            ck=out/(tag+".pt")
            torch.save(m.state_dict(),ck)
            v=Field(tag,x,seed).cuda().eval();v.load_state_dict(torch.load(ck,weights_only=True))
            assert torch.equal(v(xt),y)
            rows+=metric(y.cpu().numpy(),truth,a["time"][valid],g,tag,seed)
            print(k,seed,tag,steps,float(logs[-1]),flush=True)
        del graph
    export(out/"rows.csv",rows)
    result(dict(fold=k,seed=seed,group=str(g),len_train=len(x),n=len(xt),steps=steps,methods=len(TAGS)))

def summary(out):
    rows=[]
    for k in range(11):
        for seed in SEEDS:
            with (dep(f"fit_{k}_{seed}")/"rows.csv").open() as f:rows.extend(csv.DictReader(f))
    assert len(rows)==11*3*4*2
    export(out/"field_by_family.csv",rows)
    scores=[]
    for h in ("1","4"):
        for name in TAGS:
            ss=[v for v in rows if v["h"]==h and v["tag"]==name]
            ids=sorted(set(v["group"] for v in ss))
            assert len(ids)==11 and len(ss)==33
            keys=("q_mrad","i_A","tcp_mm","rot_mrad","p95_mm","mean_ms")
            x=np.array([[np.mean([float(r[key]) for r in ss if r["group"]==g])for key in keys]for g in ids])
            scores.append(dict(tag=name,h=h,n=len(ids),**dict(zip(keys,x.mean(0)))))
    export(out/"field_means.csv",scores)
    result(dict(windows=json.loads((dep("data")/"result.json").read_text()),networks=132,
                updates=11*len(SEEDS)*len(TAGS)*STEPS,rows=len(rows)))

def plan():
    base=RUN/"data/h"
    files=tuple(source_files())+("arm_stopping39.py","wholearm39.py",base/"dev108/SHA256SUMS",base/"metrics.tsv")
    jobs={"data":Task("mx_field.py",("data",),files=files)}
    jobs["pilot"]=Task("mx_field.py",("pilot",0,39240),("data",),gpu=4600)
    for k in range(11):
        for seed in SEEDS:
            jobs[f"fit_{k}_{seed}"]=Task("mx_field.py",("fit",k,seed),("data","pilot"),gpu=4600)
    jobs["summary"]=Task("mx_field.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    path=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="data":prepare(path)
    elif sys.argv[1]=="summary":summary(path)
    else:fit(int(sys.argv[2]),int(sys.argv[3]),path,sys.argv[1]=="pilot")
