"""Controlled timing-only contrast, with all 24 joint loads, for the calibration trajectories."""
from mx_dxservotune import *
FAST=(1.2,.28,.20,0.)
POINTS=(0,1,2,3,4,5,6,7,8,9,11)

def plan():
    verify_graph("dxservotune",True)
    files=SFILES+("mx_dxservotune.py",DIR/"dxservotune/summary/done.json")
    return {"summary":Task("mx_dxservocal.py",files=files)}

def main(out):
    data=np.concatenate([np.load(verify(DIR/f"dxservotune/p{i}")/"full.npz")["v"]for i in range(0,C_N,C_BLOCK)])
    rows=[];tests=[]
    for j,name in enumerate(MODELS_S):
        base=data[:,:,j,SETTINGS.index(DEFAULT_S)]
        alt=data[:,:,j,SETTINGS.index(FAST)]
        flags=joint_contact(alt,base)
        rows.append(dict(method=name,n=C_N,conditions=len(base)*2,**{k:int(v.sum())for k,v in flags.items()},
                         old=preference(base).mean(),new=preference(alt).mean(),
                         current_A=(alt[:,:,28:34]-base[:,:,28:34]).max(),
                         shaft_Nm=(alt[:,:,34:40]-base[:,:,34:40]).max()))
        for idx in POINTS:
            d=(alt-base)[:,:,idx].mean(1)
            r=student.ppf(1.-.025/(len(POINTS)*len(MODELS_S)),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            tests.append(dict(method=name,metric=NAMES_C[idx],n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,
                           lower=int(sum(d<0.)),old=base[:,:,idx].mean(),new=alt[:,:,idx].mean()))
    export(out/"fixed.csv",rows);export(out/"contrasts.csv",tests)
    result(dict(n=C_N,stable=DEFAULT_S,preview=FAST,comparisons=len(tests)))

if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
