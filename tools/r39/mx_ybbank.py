"""Supervision for the downstream operator. Does not construct deployment features from future labels."""
from mx_yafactor import (F0,DIR,verify,dep,Task,Path,result,export,os,np,json,sys,token,SCALES,matrix,
         actual,TOP)
from mx_yameter import blocks,key,N,GROUP,FILES
from zs_read import clocks,PEAK,IDX
from mx_wypredict import legal,files
from mx_wyfit import F as NEURAL
SRC=tuple(dict.fromkeys(F0+FILES+NEURAL+("mx_wypredict.py","mx_yafactor.py","mx_yadirect.py",
      "mx_ybbank.py","zs_read.py",DIR/"yafactor/summary/done.json")))
def kernel(k,j):
    with np.load(verify(DIR/"wykernel"/key(k,j))/"transport.npz")as z:
        arms=z["K"]
    with np.load(verify(DIR/"yadirect"/key(k,j))/"observed.npz")as z:
        return np.concatenate([arms,np.broadcast_to(np.eye(234,dtype="f").reshape(39,6,234),(*arms.shape[:3],6,234)),z["meter"]],-2)
def multiply(K,U):
    n,g=K.shape[:2]
    return (K.reshape(n,g,2379,234)@U).reshape(n,g,39,61,-1)
def teach(k,j):
    conditional=[];wave=[];hence=[];peaks=[]
    for i in range(j,j+N):
        with np.load(verify(DIR/"wameasure"/token(k,i,0))/"response.npz")as v:
            y=v["y"][...,IDX];z=v["hold"];Q=v["W"][:,:,12:]
        h=clocks(z,y[:,:,0,PEAK])
        peaks.append(np.eye(40,dtype="f")[h+1].mean(1))
        conditional.append(np.moveaxis(Q.mean(1),1,-1))
        hence.append(((y[:,:,13:61]-y[:,:,73:121])/(2.*SCALES[0])).mean(1).transpose(0,2,1))
        wave.append(z)
    t=np.stack(conditional);y=np.stack(hence)
    W=[];G=[];sensor=[]
    for i in range(j,j+N,4):
        with np.load(verify(DIR/"yaports"/key(k,i))/"response.npz")as v:
            W.append(np.moveaxis(v["W"].mean(2),3,-1));G.append(v["G"].mean(2));sensor.append(v["sensors"])
    z=np.concatenate((np.stack(wave),np.concatenate(sensor)),-1).mean(2)
    P=np.concatenate(W);C=np.concatenate(G)
    H=kernel(k,j)
    change=t[:,:,:,43:].reshape(N,2,234,48)
    J=multiply(H,change)
    assert not J[:,:,:5].any() and not J[:,:,:6,49:].any()
    assert not P[:,:,:,:5].any()and not P[:,:,:,:6,49:].any()
    assert not abs(J[:,:,:,43:49]-t[:,:,:,43:]).max()
    # Compare injected directions before and after limiting. Account for the actual clipped perturbation.
    R=P[:,:,:,:,43:49,:].reshape(N,2,2,234,48)
    E=np.stack([multiply(H,m)for m in (R[:,:,0],R[:,:,1])],2)
    gap=float(abs(R[:,:,0]-R[:,:,1]).max())
    with np.load(verify(DIR/"yadirect"/key(k,j))/"observed.npz")as v:
        gap0=float(abs(v["K"]-multiply(H,np.broadcast_to(matrix()[:,12:].astype("f"),(N,2,234,48)))).max())
        ref=v["X"]
    assert np.isfinite(P).all() and np.isfinite(J).all()
    assert abs(z[:,:,0,43:49]-ref[:,:,0,43:49]).max()<1.e-7
    return dict(level=z.astype("f"),peak=np.stack(peaks),direct=P,rd=R,G=C.astype("f"),phone=J,target=t,
          cost=y.astype("f"),clamped=E),dict(split=k,j=j,n=N,port_gap=gap,physical=gap0)
def plan():
    q={}
    for k,j in blocks():
        u=key(k,j)
        sources=tuple(DIR/"wameasure"/token(k,i,0)/"done.json"for i in range(j,j+N))
        p=tuple(DIR/"yaports"/key(k,i)/"done.json"for i in range(j,j+N,4))
        q[u]=Task("mx_ybbank.py",(k,j),files=SRC+sources+p+(DIR/"wykernel"/u/"done.json",DIR/"yadirect"/u/"done.json"))
    q["summary"]=Task("mx_ybbank.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        t=[json.loads((dep(key(k,j))/"result.json").read_text())for k,j in blocks()]
        export(out/"checks.csv",t)
        result(dict(n=sum(z["n"]for z in t),blocks=len(t),max_port=max(z["port_gap"]for z in t),max_gap=max(z["physical"]for z in t)))
    else:
        d,a=teach(sys.argv[1],int(sys.argv[2]))
        np.savez(out/"labels.npz",**d);result(a)
