"""Motion and effort tangents on both sides of the 1900 ms action boundary."""
from tn_kin import (backend,rate_source,controls,simulate,np)
from tn_solver import positions
from mx_yadirect import bound
from dx_rate import reset,CELLS
from functools import lru_cache

def source():
    text=rate_source()
    key="if constexpr(K==48)if(n>=start)v.store(r,z,err,a,s,index,vx,!mid&&!b);"
    assert text.count(key)==1
    return text.replace(key,key+"""
                    if constexpr(K==48)if(n>=start && group && !mid && !b){
                        double* partial=group+(ticks-start)*(5*12*49+50*3*48)+(ms>=1900)*12*48;
                        for(int j=0;j<6;++j)for(int l=0;l<48;++l){
                            partial[j*48+l]+=z[24+j]*vx[24+j][l];
                            partial[(j+6)*48+l]+=a.torque[j]*v.tm[j][l];
                        }
                    }""")
driver=lru_cache(None)(bound(backend.__wrapped__,rate_source=source))

def tangent(p,co,cmd,goal,basis):
    assert cmd.shape==(48,6)and basis.shape==(48,8)and not basis[:10].any()
    assert p.shape==(128,)and co.shape==(48,CELLS)
    x,u=[np.copy(a,order="C")for a in reset(p)]
    plan=np.zeros((48,21));plan[:,:6]=cmd;plan[:,13:]=basis
    target=goal[500:].copy(order="C")
    assert target.shape==(1900,3)
    tr=np.empty((2400,80));obs=np.empty((48,12));cost=np.empty((3,25))
    G=np.empty((3,25,48));out=np.empty_like(cmd)
    size=190*12*49;stop=size+1900*3*48
    block=np.zeros(stop+2*12*48)
    def ptr(a):
        assert a.flags.c_contiguous and a.dtype==np.float64
        return a.ctypes.data
    rc=driver()(48,ptr(p),ptr(co),ptr(plan),48,10,2,3,*map(ptr,(x,u,target,tr,obs,cost,G,block,out)))
    if rc:raise ArithmeticError(rc)
    region=block[:size].reshape(-1,12,49)
    tcp=block[size:stop].reshape(-1,3,48)
    parts=block[stop:].reshape(2,12,48)*2./2400.
    err=abs(parts.sum(0)-G[2,1:13]*(cost[2,1:13,None]*3800./2400.)).max()
    assert np.isfinite(block).all()and np.isfinite(G).all()and np.isfinite(tr).all()and err<1.e-7,err
    return dict(tr=tr,J=G,region=region,tcp=tcp,score=cost,U=out,parts=parts,gap=err)

def directional(d,tr):
    a=d.span;axis=d.goal[a+500]-d.goal[0];axis/=np.linalg.norm(axis)
    err=(tr[500:,60:63]-d.goal[500:])@axis*1.e3
    return np.r_[err[a:900],-err[a+900:]],axis
def samples(d,tcp,axis):
    proj=np.einsum("ijk,j->ik",tcp,axis)*1.e3
    return np.vstack([proj[d.span:900],-proj[900+d.span:]])
def geometry(d,p,co,start):
    B=controls(start)
    v=tangent(p,co,d.cmd,d.goal,B)
    y,J=positions(d,v,True)
    peak,axis=directional(d,v["tr"])
    assert abs(max(0.,peak.max())-y[4])<1.e-8
    slopes=samples(d,v["tcp"],axis)
    n=900-d.span
    # Do not sample across the discontinuity in the signed requested direction.
    keep=np.unique(np.r_[np.arange(0,n,20),n-1,np.arange(n,len(peak),20),len(peak)-1,
                        np.argmax(peak[:n]),n+np.argmax(peak[n:])])
    return dict(y=y,J=J,tops=v["region"][:,:,0],peaks=v["region"][:,:,1:],B=B,par=p,wire=v["U"],
        angles=slopes[keep],delta=y[4]-peak[keep],parts=v["parts"],gap=v["gap"])
def square(tr):
    x=tr[:,np.r_[24:30,42:48]]
    return np.stack([(q*q).sum(0)/2400. for q in (x[500:1900],x[1900:])])
def test(d,p,co,start):
    from tn_kin import tangent as original
    basis=controls(start)
    act=tangent(p,co,d.cmd,d.goal,basis);ref=original(p,co,d.cmd,d.goal,basis)
    old=max(float(abs(ref[k]-act[k]).max()) for k in ("tr","J","tcp","score","region","U"))
    assert old<1.e-8,old
    u,ax=directional(d,act["tr"])
    sp=samples(d,act["tcp"],ax)
    diff=[];dis=[];skip=0;eps=1.e-7
    for j in range(48):
        v=basis@np.eye(48)[j].reshape(8,6)
        x=d.cmd+v*eps;y=d.cmd-v*eps
        a,b=[simulate(p,co,z,d.goal)for z in (x,y)]
        if max(abs(a["U"]-x).max(),abs(b["U"]-y).max())>1.e-11:skip+=1;continue
        q=(square(a["tr"])-square(b["tr"]))/(2.*eps)
        w=(directional(d,a["tr"])[0]-directional(d,b["tr"])[0])/(2.*eps)
        for num,ref0,place in ((q,act["parts"][:,:,j],diff),(w,sp[:,j],dis)):
            place.extend((abs(num-ref0)/(1.+abs(num)+abs(ref0))).ravel())
    return dict(old=old,gap=act["gap"],skip=skip,directions=48-skip,squared=np.quantile(diff,[.5,.95,1.]).tolist(),
                stop=np.quantile(dis,[.5,.95,1.]).tolist())
