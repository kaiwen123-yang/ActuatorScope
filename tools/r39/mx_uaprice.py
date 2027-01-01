"""The same actuator and same standardized shocks at two known measurement noise scales."""
from mx_uamask import *
from yi_decide import EF,grid,GRID,PRE,DENSE,torch,noise,forecast3,posterior,prices,prepare,late,checksum
from mx_wlgrade import parent_metrics,GROUP
from ws7_grid import bank
from ye_price import future
SCALES=(1.,2.)
LABELS=("D5","N5","A5","D7","N7","A7","D0","N5_fixed","A5_fixed","N7_fixed","A7_fixed")
AF=tuple(dict.fromkeys(FROM+EF+("mx_uamask.py","mx_uaprice.py","yi_decide.py","mx_wlgrade.py","mx_wfgrade.py",
        "ws7_grid.py",DIR/"uamask/summary/done.json")))
def material(r,j,h):
    m=np.load(verify(DIR/"uamask"/which(r,j))/(which(r,h)+".npz"))["mask"]
    return source(r,j,h),m
def assets(r,j):return tuple(DIR/g/which(r,j)/"done.json"for g in ("uaprep","uamask"))
def decide(H,L,e,C,ok):
    # H and L are divided by the standard deviation multiplier. This is equivalent to multiplying noise.
    bits=(L[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
    P=forecast3(H,bits[:,:,:6]);shape=prepare(P,C,ok);choices=[];values=[];gap=0.
    for t in (5,7):
        q,p,g,_=prices(P,H,C,ok,shape,t,64)
        choices.append(q);values.append(p);gap=max(gap,g)
    assert torch.equal(choices[0][0],choices[1][0])
    P4=posterior(P,bits[:,:,6:8],H[:,None,:,0,0,6:8])
    proof=[checksum(bits)];commands=[]
    for t,q in zip((5,7),choices):
        act,v=late([P4],H,C,ok,q,L,e,t);proof.append(checksum(v))
        assert torch.equal(act[:,:,0,:3]//49,torch.stack(q,2))
        commands.append(act[:,:,0,:3])
    first=torch.stack((*choices[0],*choices[1][1:]),-1)
    z=torch.cat((*commands,first*49+shape[1].gather(2,first)),-1)
    assert ok.flatten(1).gather(1,z.flatten(1)).all()
    return z.cpu().numpy().astype("i2"),torch.stack(values,2).cpu().numpy(),dict(check=proof,gap=gap)
def run(r,j,out):
    setup(72851);checks=[];g=0.
    for h in range(j,j+4*STEP,STEP):
        d,m=material(r,j,h)
        H,V=grid(d,GRID,40);C=V[...,0].flatten(3)
        w,e=noise(r,h,len(m));L=grid(d,w,DENSE)[0]
        ok=torch.as_tensor(m,device=H.device)
        ids,values,proof=zip(*(decide(H/s,L/s,e,C,ok)for s in SCALES))
        np.savez(out/(which(r,h)+".npz"),cmd=ids,value=values)
        checks.append([p["check"]for p in proof]);g=max(g,*(p["gap"]for p in proof))
    result(dict(r=r,j=j,checks=checks,gap=g,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={which(r,j):Task("mx_uaprice.py",(r,j),files=AF+assets(r,j),gpu=13000)for r,j in pieces()}
    q["summary"]=Task("mx_uaprice.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(n=len(ROOTS)*COUNT,settings=SCALES,methods=LABELS,gap=max(z["gap"]for z in x),peak=max(z["peak_mb"]for z in x)))
    else:run(*map(int,sys.argv[1:]),out)
