"""Evaluate model transfer, then assess changed-policy recombinations using the old first trajectory."""
from mx_vpfit import *
from dx_contactctl import joint_contact
from mx_flow import TOP
F2=F+("mx_vpgrade.py","dx_contactctl.py","mx_vppair.py",TOP/"experiments/r39/vp_gate.md",
  DIR/"vpfit/summary/done.json",DIR/"vppair/summary/done.json",
  *(DIR/"vpfit"/name(*j)/"done.json"for j in jobs()),
  *(unit(g,j)/"done.json"for g in ("vfpaired","vppair","vdmain","vcref")for j in range(len(POP))))
def plan():return {"summary":Task("mx_vpgrade.py",files=F2)}
@torch.no_grad()
def infer(d,k,f):
    x,s=inputs(d,k);vals=[]
    for j in SEED:
        p=verify(DIR/"vpfit"/name(k,f,j));net=Risk()
        net.load_state_dict(torch.load(p/"risk.pt",map_location="cpu",weights_only=True))
        with np.load(p/"training.npz")as n:q=torch.from_numpy(np.clip((x-n["mean"])/n["sd"],-8,8))
        net.eval();z=net(q)
        vals.append(torch.cat((torch.sigmoid(z[...,:3]),torch.sinh(z[...,3:].clamp(-9,9))),-1).numpy())
    u=np.mean(vals,0);u[...,3]*=s
    return u
def panel(d,ids):
    masks=[];preds=[];notes=[]
    for k in KINDS:
        mask=np.zeros(len(ids),bool);pred=np.empty((len(ids),24,4))
        for f in range(2):
            prior,index=packet("vfpaired",training(f));cut=np.quantile(infer(prior,k,f)[...,1].max(1),.25)
            take=ids//72==f
            assert not np.intersect1d(index,ids[take]).size and (index%4<2).all()
            sub={p:d[p][take]for p in ("pred","pair","size")}
            val=infer(sub,k,f);pred[take]=val
            mask[take]=val[...,1].max(1)<=cut
            notes.append(dict(method=k,target=POP[72*f][0],training=POP[72*(1-f)][0],parents=len(set(index)),n=len(index),cut=cut,
                  target_pairs=int(take.sum()),accept=int(mask[take].sum())))
        masks.append(mask);preds.append(pred)
    return np.stack(masks,-1),np.stack(preds,1),notes
def score(out):
    setup(71126)
    d,ids=packet("vppair",range(len(POP)))
    m,p,notes=panel(d,ids);delta=d["actual"][:,1,6:]-d["actual"][:,0,6:]
    y=(delta[...,None]>1.e-7+d["actual"][:,0,6:,None]*np.r_[0.,.01,.05])
    train=[];score=[];audit=[]
    flag=np.zeros((144,3,2,len(KINDS)),bool)
    flag[ids,d["h"],d["rep"]]=m
    a=[];b=[];base=[]
    for j in range(144):
        with np.load(verify(unit("vdmain",j))/"live.npz")as f:
            old=f["y"][:,::2,3];new=f["y"][:,::2,2]
            active=abs(f["z"][:,::2,2]-f["z"][:,::2,3]).max((-1,-2))>1.e-10
        with np.load(verify(unit("vcref",j))/"scores.npz")as f:base.append(f["y"][:,::2,0])
        check=np.zeros((3,2),bool);check[d["h"][ids==j],d["rep"][ids==j]]=True
        assert np.array_equal(active,check)
        a.append(old);b.append(new)
    a=np.stack(a);b=np.stack(b);base=np.stack(base)
    Y=np.concatenate((a[:,:,:,None],b[:,:,:,None],np.where(flag[...,None],b[:,:,:,None],a[:,:,:,None])),axis=3)
    s=joint_contact(Y,base[:,:,:,None])
    for g,sel in (("all",np.arange(144)),("known",np.flatnonzero(np.arange(144)%4<2)),("novel",np.flatnonzero(np.arange(144)%4>=2))):
        t=np.isin(ids,sel);idx=ids[t];parents=np.unique(idx)
        avg=lambda x:float(np.mean([x[idx==j].mean()for j in parents]))
        for l,k in enumerate(KINDS):
            prob=p[t,l,:,:3];loss=abs(p[t,l,:,3]-delta[t])
            for h in range(3):
                truth=y[t,:,h];w=m[t,l]
                err=(prob[...,h]-truth)**2
                train.append(dict(group=g,method=k,percent=(0,1,5)[h],parents=len(parents),n=int(t.sum()),accept=int(w.sum()),
                   increased=int(truth.any(-1).sum()),passed_increase=int((truth.any(-1)&w).sum()),rejected_clear=int((~truth.any(-1)&~w).sum()),
                   brier=avg(err),current_mA=1000.*avg(loss[:,np.r_[0:6,12:18]]),torque_mNm=1000.*avg(loss[:,np.r_[6:12,18:24]])))
        for j,k in enumerate(("late","rolling",*KINDS)):
            good=s["joint"][sel,:,:,j];G=(base[sel,:,:,1]-Y[sel,:,:,j,1])*1000.
            score.append(dict(group=g,method=k,n=len(sel),task=int(s["task"][sel,:,:,j].all((1,2)).sum()),
                 full=int(good.all((1,2)).sum()),large=int((good&(G>10.)).all((1,2)).sum()),
                 high=int(s["over5"][sel,:,:,j].any((1,2)).sum()),cells=int(good.sum()),slide_mN=G.mean()))
    for k,v in (("risk",train),("controls",score),("threshold",notes)):export(out/(k+".csv"),v)
    np.savez(out/"scores.npz",mask=m,est=p,index=ids,selected=Y)
    result(dict(systems=len(POP),active=len(ids),parents=len(set(ids)),fits=len(jobs()),grids=6,methods=4))
if __name__=="__main__":score(Path(os.environ["MX_OUT"]))
