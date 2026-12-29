"""Postselection checks for both the 200ms change and the subsequent 350ms hand-back."""
from mx_transfer import *

def read(out):
    arrays=[];data=[];times=[]
    info=lambda k:json.loads((dep(k).parents[1]/"done.json").read_text())
    last=max(info(f"lock{i}")["ended"]for i in range(0,N_X,B_X))
    first=min(info(f"play{i}")["started"]for i in range(0,N_X,B_X))
    assert last<=first
    for i in range(0,N_X,B_X):
        with (dep(f"play{i}")/"transfer_rows.csv").open()as f:arrays+=list(csv.DictReader(f))
        with np.load(dep(f"lock{i}")/"lock.npz")as h:
            times.extend(zip(h["tfit"],h["tplan"],h["calls"]))
    assert len(arrays)==N_X*2*4*6*2
    paired=[];groups={}
    for mode in REGIMES:
        for m in MODEL_NAMES:
            r=[x for x in arrays if x["mode"]==mode and x["method"]==m]
            r.sort(key=lambda x:(int(x["parent"]),int(x["phase"]),x["scope"]))
            assert len(r)==4*N_X
            v=lambda k:np.array([float(a[k]) for a in r]).reshape(N_X,2,2)
            assert np.all(v("base")>0.)
            gain=v("gain");charge=v("bad")
            both=(v("win")==1).all(2)
            plus5=(v("above5")==1).any(2)
            risk=(charge==1).any(2)
            groups[mode,m]=np.stack([gain[:,:,0],gain[:,:,1],both,risk,plus5],2).mean(1)
            data.append(dict(mode=mode,method=m,n=N_X*2,selected=int(v("change")[:,:,0].sum()),
                chosen_shift=int(v("picked")[:,:,0].sum()),mean_members=v("members").mean(),
                base_200=v("base")[:,:,0].mean(),gain_200=gain[:,:,0].mean(),
                base_550=v("base")[:,:,1].mean(),gain_550=gain[:,:,1].mean(),
                wins_200=int(v("win")[:,:,0].sum()),wins_550=int(v("win")[:,:,1].sum()),
                wins_all=int(both.sum()),parents_all=int(both.all(1).sum()),
                increased=int(risk.sum()),plus5=int(plus5.sum()),
                worse=int(v("worse").any(2).sum()),worst_550=gain[:,:,1].min()))
    for mode in REGIMES:
        for m,r in (("recent","ten"),("full","ten"),("full","recent"),("warm","full"),
                    ("library","full"),("consensus","library")):
            for j,field in enumerate(("gain200_mm","gain550_mm","both","extra","plus5")):
                x=groups[mode,m][:,j]-groups[mode,r][:,j]
                paired.append(dict(mode=mode,test=m,ref=r,metric=field,n=len(x),diff=x.mean(),se=x.std(ddof=1)/np.sqrt(len(x))))
    for v in paired:
        band=student.ppf(1-.025/len(paired),v["n"]-1)*v["se"]
        v.update(low=v["diff"]-band,high=v["diff"]+band)
    export(out/"transfer.csv",data);export(out/"transfer_pairs.csv",paired)
    times=np.array(times)
    result(dict(last_lock=last,first_truth=first,roots=N_X,decisions=len(arrays)//2,
                calls=int(times[:,2].sum()),joint_comparison_seconds=np.percentile(times[:,:2].sum(1),[0,50,95,100]).tolist(),
                pairs=len(paired),scope="offline_development"))

if __name__=="__main__":read(Path(os.environ["MX_OUT"]))
