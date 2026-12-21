"""Compare physical tangent, full-path finite changes and cross-group alignment on training rows."""
from pathlib import Path
import argparse
import numpy as np
from p33_fit import digest
from p33_fit import old,params,tangent,tame,CODE as BASE,configure,slice_data,store_json
from p25_prepare import reconstruct,integrate
import p21_cache as pc

CODE={**BASE,Path(__file__).name:digest(Path(__file__))}
STEPS=[1.e-8,1.e-4]
SCALE=np.array([.02,.8,.45])


def reference(x,a,delta):
    # Double precision through the non-tangent P11 code to avoid quantizing small secants.
    p=params(a,delta)
    lib=pc.native(x)
    s,_=reconstruct(lib,a["rx"],p)
    t,_,q=integrate(lib,s.reshape(-1,19),p.reshape(-1,16),a["plan"].repeat(4,0),a["gain"].repeat(4,0))
    t=t[:,:,::5];q=q[:,:,::5]
    gap=p[...,6].reshape(-1,1,1)
    d=t[...,0]-t[...,2];g=np.where(gap>0,np.tanh(d/gap.clip(1.e-15)),1.)
    moment=160.*(d-gap*g)+.28*g*g*(t[...,5]-t[...,8])
    return np.stack([q,t[...,1],moment],-1).reshape(len(p),4,7,40,3)


def length(a):
    return np.sqrt(np.sum((a/SCALE)**2,axis=(2,3,4)))


def evaluate(x,c,q):
    n=len(q["p"])
    zero=np.zeros((n,4,6))
    y,d,g,act=tangent(x,c,q,zero)
    np.testing.assert_allclose(reference(x,q,zero),y,atol=1.e-8,rtol=1.e-7)
    raw=np.concatenate([d,g],-1)
    grouped=[];local=[];wide=[];density=[]
    for a in (d,g):
        clipped,scale=tame(a)
        active=(scale>1.).any((2,3,4))
        grouped.append(np.where(active[:,:,None,None,None,None],0.,a));local.append(clipped)
        wide.append(active);density.append((scale>1.).mean((2,3,4)))
        assert np.max(np.abs(clipped))<=1000.000001
        np.testing.assert_array_equal(a[scale==1],clipped[scale==1])
    candidates=[raw,np.concatenate(grouped,-1),np.concatenate(local,-1)]
    err=np.empty((n,4,6,2,3))
    magnitudes=np.empty((n,4,6))
    for col in range(6):
        magnitudes[:,:,col]=length(raw[...,col])
        for k,eps in enumerate(STEPS):
            t=zero.copy();t[...,col]=eps
            num=(reference(x,q,t)-reference(x,q,-t))/(2*eps)
            # Symmetric normalized error bounded by 1, including vanishing coordinates.
            for j,value in enumerate(candidates):
                der=value[...,col]
                err[:,:,col,k,j]=length(num-der)/(length(num)+length(der)+1.e-8)
    align=[]
    for z in (raw,raw[:,:,1:]-raw[:,:,:1]):
        h=(z/SCALE[:,None]).reshape(n,4,-1,6)
        norm=np.linalg.norm(h,axis=2)
        u=h/norm.clip(1.e-10)[:,:,None,:]
        gram=np.einsum("bwia,bwic->bwac",u,u)
        both=np.abs(gram[:,:,:3,3:]).max((2,3))
        align.append(np.stack([both,np.abs(gram[:,:,1,2]),(norm[:,:,:3]>1.e-7).sum(2)],2))
    return dict(error=err,activation=act,magnitude=magnitudes,wide=np.stack(wide,-1),
                density=np.stack(density,-1),alignment=np.stack(align,2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","c","z"):p.add_argument(k,type=Path)
    a=p.parse_args();configure(5101)
    b=old.prior.arrays(a.x,a.c,"impact")
    # Eight distinct parents in each 32-parent block, cycle all eight within-parent variants.
    ix=np.arange(0,1024,4)*8+np.arange(256)%8
    output=[]
    for i in range(0,len(ix),16):
        output.append(evaluate(a.x,a.c,slice_data(b,ix[i:i+16])))
        print("PASS",i+16,flush=True)
    f=a.z/"export/p33_gradient.npz";assert not f.exists()
    np.savez_compressed(f,index=ix,**{k:np.concatenate([r[k] for r in output]) for k in output[0]})
    store_json(f.with_suffix(".json"),dict(code=CODE,sha=digest(f),hardware=False,steps=STEPS,train=19122001,
              source=old.prior.tag(a.c,"vote_value",5101)["inputs"]))
