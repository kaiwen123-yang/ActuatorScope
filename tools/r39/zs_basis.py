"""Ten independent, normalized temporal functions per joint.
P maps 60 coefficients to all 234 future position-reference coordinates."""
import numpy as np
from zp_move import (ZP_FILES,collect,record,physics,learned,load_control,weigh,models,ensemble,packseq,
                      PEAK,DRY,sw_sample,plant,episode,wrap,scale_for)
from mx_zldata import keys
from zk_solve import transform
from mx_flow import DIR,verify
from functools import lru_cache
FILES=ZP_FILES+("zs_basis.py","mx_zldata.py")
GROUP={"fit":(4130011,432),"cal":(4130012,72),"dev":(4130013,96)}
EPS=.00003
IDX=np.r_[0:6,16:40]
def person(k,j):return j if k=="dev"else j//2*4+j%2
def prep_code(k,j):
    return 2*int(k!="dev" and np.random.default_rng([GROUP[k][0],j,52011]).random()<.25)
@lru_cache(None)
def basis():
    B=np.zeros((39,10))
    for row,L,col,K in ((0,5,0,2),(5,34,2,8)):
        x=np.linspace(0.,K-1,L)
        B[row:row+L,col:col+K]=np.maximum(1.-abs(x[:,None]-np.arange(K)),0.)
    assert np.linalg.matrix_rank(B)==10 and abs(B.sum(1)-1).max()<1.e-12
    return B
@lru_cache(None)
def matrix():return np.kron(basis(),np.eye(6))
def changes():
    grid=matrix().T.reshape(60,39,6)
    return np.concatenate([np.zeros((1,39,6)),grid*EPS,-grid*EPS])
def full(history,past,y,G):
    # Convert the forecast's suffix RMS derivative to its full-window counterpart.
    motor=history[:,:72].reshape(25,6,12);x=history[:,72:]
    v=np.column_stack((x[:,5]-x[:,6],np.linalg.norm(x[:,1:3],axis=-1),motor[:,:,3],motor[:,:,9]))
    a=(v*v).sum(0);b=(v[20:]**2).sum(0)
    prefix=np.r_[a[0],b[0],a[1],b[1],np.zeros(2),a[2:],np.zeros(12)]
    L=np.r_[39.,21.,39.,21.,0.,0.,np.full(12,39.),np.zeros(12)]
    K=np.r_[64.,26.,64.,26.,1.,1.,np.full(12,64.),np.ones(12)]
    Y=y[:30].copy()
    avg=L>0
    val=np.sqrt((prefix+L*Y*Y)/K)
    scale=np.ones(30);scale[avg]=(Y*L/(K*np.maximum(val,1.e-12)))[avg]
    scale[PEAK]=Y[PEAK]+DRY>=past
    Y[avg]=val[avg]
    Y[PEAK]=np.maximum(Y[PEAK],past)
    return Y,scale[:,None]*G[:,:234]
def indicators(packet,b,G,lift,net):
    v,ctx,past,geo,qr,offset=packet
    h=np.column_stack([ctx["ports"].reshape(25,-1),ctx["past"]])
    models=[*b,net]
    base,grad=map(np.stack,zip(*(full(h,past,w["y"],w["G"])for w in models)))
    grad=grad@matrix()
    q=qr+np.exp(-np.arange(1,40)[:,None]/8.)*offset[None,:]
    return dict(h=h,aux=ctx["diag"],ref=b[0]["trace"],corrected=lift.base,
          past=past,base=base,response=grad,scale=scale_for(b[0]),q=q)
def capture(a,d,nets,reader):
    p=record(a,d,nets);b,G=physics(p)
    lift,net,_=learned(p[0],p[1],b[0],G,reader)
    x=indicators(p,b,G,lift,net)
    return dict(**x,cmd=d["cmd"])
def prepare(k,j,m,w,nets,reader):
    r=GROUP[k][0];i=person(k,j);tap=prep_code(k,j)
    s=sw_sample(r,i);views=[]
    for key in keys(i):
        a,d=collect(s,m,w,r,key,tap)
        v=capture(a,d,nets,reader)
        if views:
            np.testing.assert_array_equal(views[0]["h"][:20],v["h"][:20])
            np.testing.assert_array_equal(views[0]["cmd"][:21],v["cmd"][:21])
        views.append(v)
    plant.robot.cache_clear()
    return packseq(views)
def teacher(k,j,m,w,cmd,grid):
    i=person(k,j);r=GROUP[k][0];s=sw_sample(r,i);tap=prep_code(k,j)
    y=[];slope=[];level=[];bend=[]
    for index,key in enumerate(keys(i)):
        arms=[];g=[];b=[];mid=[]
        for rep in (0,1):
            costs=[];traces=[]
            for n,z in enumerate(grid):
                q=episode(s,m,w,r,key,tap=tap,z=wrap(z),rep=rep)
                np.testing.assert_array_equal(cmd[index],q["cmd"][:25])
                if n==0:before=q["cmd"][:30].copy()
                if n and (n-1)%60>=12:np.testing.assert_array_equal(before,q["cmd"][:30])
                costs.append(q["y"]);traces.append(q["trace"][25:])
            arm=np.stack(costs);t=np.stack(traces)
            assert arm.shape==(121,40)and t.shape==(121,39,49)
            arms.append(arm)
            g.append((t[1:61]-t[61:])/(2.*EPS))
            b.append(t[0])
            mid.append(np.sqrt(((t[1:61]+t[61:]-2.*t[:1])**2).mean((0,1))))
        y.append(arms);slope.append(g);level.append(b);bend.append(mid)
    plant.robot.cache_clear()
    # Signed local response and curvature diagnostic, not an archive of entire rollouts.
    return dict(y=np.asarray(y),derivative=np.asarray(slope,dtype="f"),
                hold=np.asarray(level),nonlinear=np.asarray(bend),parent=i,tap=tap)
