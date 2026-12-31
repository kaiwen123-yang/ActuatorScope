"""Held measurement realizations on one post-hoc outlier. The taped corrections may not be adapted."""
from mx_zfcase import ROOT,PARENT,FCASE
from mx_zxtrial import *
METHODS=("original","joint_0.36","joint_0.65","no_response_1.00")
FIRST=66
PARTS=tuple(range(FIRST,FIRST+64,8))
def run_block(j,out):
    r,i=ROOT,PARENT;s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    p=verify(DIR/"zfstep/lock")
    names=json.loads((p/"result.json").read_text())["arms"]
    data=np.load(p/"offers.npz")
    selected=[names.index(k)for k in METHODS]
    assert data["legal"][:,selected].all()
    u=data["z"][:,selected];trials=[];count=0
    for rep in range(j,j+8):
        rows=[]
        for h,w in enumerate(ws):
            for den in (2,4):
                a=[]
                for z in [np.zeros((39,6)),*u[h]]:
                    q=episode(s,m,w[0],r,i,0,wrap(z),sub=den,rep=rep);count+=1
                    if not a:common=q["cmd"][:30]
                    np.testing.assert_array_equal(common,q["cmd"][:30])
                    a.append(q["y"])
                rows.append(a)
        trials.append(rows)
    assert np.isfinite(trials).all()
    np.savez(out/"cells.npz",y=trials)
    result(dict(first=j,calls=count))
def finish(out):
    values=[dep("p"+str(j))for j in PARTS];y=np.concatenate([np.load(t/"cells.npz")["y"]for t in values])
    v=y[:,:,1:];b=y[:,:,:1];f=joint_contact(v,b);gain=b-v;rows=[];loss=[]
    for j,name in enumerate(METHODS):
        ok=f["joint"][:,:,j]
        rows.append(dict(method=name,parents=1,draws=64,task=int(f["task"][:,:,j].all(1).sum()),
             joint=int(ok.all(1).sum()),large=int((ok&(gain[:,:,j,1]>.01)).all(1).sum()),
             high=int(f["over5"][:,:,j].any(1).sum()),min_N=gain[:,:,j,1].min(),
             mean_N=gain[:,:,j,1].mean(),worst_I5_A=-gain[:,:,j,20].min(),cells=int(ok.sum())))
        for k in range(24):
            q=-gain[:,:,j,16+k]
            loss.append(dict(method=name,metric=("Irms","Trms","Ipeak","Tpeak")[k//6],axis=k%6+1,
                  draw_fails=int((q>1.e-7).any(1).sum()),max_change=q.max()))
    export(out/"hold.csv",rows);export(out/"channels.csv",loss)
    result(dict(root=ROOT,i=PARENT,start=FIRST,end=FIRST+63,calls=sum(json.loads((p/"result.json").read_text())["calls"]for p in values)))
def plan():
    f=FCASE+("mx_zfcase.py","mx_zfstep.py",DIR/"zfstep/lock/done.json",DIR/"zfstep/score/done.json")
    jobs={"p"+str(j):Task("mx_zfnoise.py",(j,),files=f)for j in PARTS}
    jobs["summary"]=Task("mx_zfnoise.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="report":finish(out)
    else:run_block(int(sys.argv[1]),out)
