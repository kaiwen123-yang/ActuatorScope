"""Lock the reversal before opening post-reversal packets. All comparisons pay the entire inferred program cost."""
from mx_vamask import *
from yi_decide import (EF,grid,GRID,PRE,DENSE,torch,noise,forecast3,posterior,prices,prepare,late,checksum)
from mx_wlgrade import parent_metrics,GROUP
from ws7_grid import bank
STAGES=((5,64),(7,64),(7,128))
LABELS=("D_fixed","D5","N5","A5","D7","N7","A7","N128","A128","agree","N7_fixed","A7_fixed")
AF=tuple(dict.fromkeys(FROM+EF+("mx_vamask.py","mx_vaissue.py","yi_decide.py","mx_wlgrade.py","mx_wfgrade.py",
        "ws7_grid.py",DIR/"vamask/summary/done.json")))
def material(r,j,h):
    mask=np.load(verify(DIR/"vamask"/which(r,j))/(which(r,h)+".npz"))["mask"]
    return source(r,j,h),mask
def refs(r,j):
    return tuple(DIR/g/which(r,j)/"done.json"for g in ("vaprep","vamask"))
def select(d,mask,r,h):
    H,V=grid(d,GRID,40);C=V[...,0].flatten(3)
    w,e=noise(r,h,len(mask));L=grid(d,w,DENSE)[0]
    bits=(L[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
    P=forecast3(H,bits[:,:,:6]);ok=torch.as_tensor(mask,device=P.device);shape=prepare(P,C,ok)
    groups=[];pred=[];gaps=[]
    for t,draws in STAGES:
        q,p,g,_=prices(P,H,C,ok,shape,t,draws)
        groups.append(q);pred.append(p);gaps.append(g)
    d0,N,A=groups[1];_,N1,A1=groups[2]
    assert torch.equal(d0,groups[0][0])and torch.equal(d0,groups[2][0])
    agree=(A!=N)&(N==N1)&(A==A1)
    # No later packet has entered the above choices.
    P4=posterior(P,bits[...,6:8],H[:,None,:,0,0,6:8])
    ids=[];proof=[checksum(bits[:,:,:6]),checksum(bits)]
    for (t,_),q in zip(STAGES,groups):
        act,v=late([P4],H,C,ok,q,L,e,t)
        labs=act[:,:,0,:3];assert torch.equal(labs//49,torch.stack(q,2))
        ids.append(labs);proof.append(checksum(v))
    def fixed(i):return i*49+shape[1].gather(2,i[:,:,None]).squeeze(-1)
    sel=torch.cat([fixed(d0)[...,None],ids[0],ids[1],ids[2][...,1:],
                   torch.where(agree,ids[1][:,:,2],ids[1][:,:,1])[...,None],fixed(N)[...,None],fixed(A)[...,None]],-1)
    assert ok.flatten(1).gather(1,sel.flatten(1)).all()and sel.shape[-1]==len(LABELS)
    return dict(ids=sel.cpu().numpy().astype("i2"),expected=torch.stack(pred,2).cpu().numpy()),dict(checks=proof,gap=max(gaps))
def plan():
    q={which(r,j):Task("mx_vaissue.py",(r,j),files=AF+refs(r,j),gpu=13000)for r,j in pieces()}
    q["summary"]=Task("mx_vaissue.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(n=COUNT*len(ROOTS),methods=LABELS,gap=max(x["gap"]for x in a),memory=max(x["MB"]for x in a)))
    else:
        setup(70352);r,j=map(int,sys.argv[1:]);logs=[]
        for h in range(j,j+4*STEP,STEP):
            d,u=select(*material(r,j,h),r,h);np.savez(out/(which(r,h)+".npz"),**d);logs.append(u)
        result(dict(r=r,j=j,proof=logs,gap=max(t["gap"]for t in logs),MB=torch.cuda.max_memory_allocated()/1.e6))
