"""Three alternative slow shaper laws with the same explicit rotor/transmission dynamics."""
from mx_dxshape import *
from dx_rate import *
MFILES=VF+HIDDEN_FILES+("mx_dxshape.py","dx_mixture.py",DIR/"dxshape/summary/done.json")
POSITIONS=(2,3,4,5)
SEL_Y=np.r_[0:24,27:39]
def compact(packets):
    z=np.stack([[a["z"]for a in v]for v in packets])
    cost=np.array([[a["value"]for a in v]for v in packets])
    return dict(z=z[-1],objective=cost,mode=np.asarray(np.argmin(cost[-1])))

def encode(d,bank):
    # No post-cut observation or shape name is passed in d. Last observed transition is 650..700.
    saved=compact(bank)
    cost=saved["objective"]
    best=int(saved["mode"])
    y=d["obs"][1:]
    u=d["u"][:P]
    delta=np.diff(u,axis=0,prepend=d["q"][None])
    amp=y[:,6:]-d["obs"][0,6:]
    dq=y[:,:6]-d["obs"][:-1,:6]
    inp=[x.T for x in (delta/.02,dq/.012,amp/.5,(u-y[:,:6])/.02)]
    inp.extend([np.eye(6),d["q"][:,None],d["obs"][0,6:,None]*.2])
    fits=[];roots=[];masks=[]
    for j,info in enumerate(bank[-1]):
        V=info["V"];n=len(V)
        e,w=np.linalg.eigh(.5*(V+V.T))
        assert e.min()>-1.e-8
        root=np.zeros((67,67))
        root[:n,:n]=(w*np.sqrt(e.clip(0.,None)))@w.T
        mask=(np.arange(67)<n).astype(float)
        sigma=np.linalg.norm(root,axis=1)
        actual_step=info["z"]-bank[-2][j]["z"]
        # Parameter coordinates, axis index, residual chronology, information and other model scores.
        params=[a[1:].reshape(11,6).T for a in (info["z"],sigma*3.,actual_step*5.)]
        raw=info["raw"];res=info["res"]
        err=[a.T for a in (raw[:,:6],raw[:,6:],res[:,:6],res[:,6:])]
        rank=np.log1p(cost*.01)
        ctx=np.r_[info["z"][0],sigma[0]*100.,actual_step[0]*100.,
                  np.eye(3)[j],np.eye(3)[best],rank.ravel(),np.log1p(cost[-1,j]/100.),
                  np.log1p(np.mean(res**2)),np.sum(abs(delta)>.01)/30]
        vals=np.column_stack(params+err+inp+[np.tile(ctx,(6,1))])
        fits.append(vals);roots.append(root);masks.append(mask)
    return dict(**saved,feat=np.stack(fits).clip(-10.,10.),mask=np.stack(masks),root=np.stack(roots))

def run_features(d,co,geo,labels=False):
    bank=filter_bank(d,co,geo)
    a=encode(d,bank)
    if not labels:return a,None
    response=[];jac=[]
    for j in range(3):
        rows=[];cols=[]
        for k in POSITIONS:
            r,Dm=derivatives(d,co,geo,a["z"][j],j,d["changes"][k],fb=d["gain"][k])
            rows.append(r);cols.append(Dm)
        response.append(rows);jac.append(cols)
    return a,dict(base=np.array(response,dtype="f"),jac=np.array(jac,dtype="f"))

def packet_group(group):
    p=verify(DIR/"dxshape"/group,False)
    with np.load(p/"packets.npz")as v:
        return {k:v[k]for k in ("obs","q","u","base","goal","changes","gain","m0")}

def at(raw,i):
    return {k:v[i]for k,v in raw.items()}

def diagnostic(seed,i):
    d,*_=hidden_init(seed,i,"reversal",i%2)
    co=compile_geo(d);g=Geometry(d["q"])
    rng=np.random.default_rng([seed,i,724])
    v=rng.uniform(-1.,1.,67)
    z=.57*rng.uniform(-1.,1.,67)
    # Right and left limits are kept away from integer arrival times.
    z[25:31]=.28
    a,j=derivatives(d,co,g,z,2,ZERO8)
    p=model_vector(g,z,2)
    h=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P)["snap"]
    B=basis("hinge")
    out=forecast_native(p,co[P:],next_law(d),1,48,h,d["xyz"],B)
    h0=1.e-6
    state=lambda sign:derivatives(d,co,g,z+sign*h0*v,2,ZERO8)[0]
    diff=(state(1.)-state(-1.))/(2.*h0)
    t=rng.uniform(-1.,1.,(8,6))
    move=lambda w:forecast_native(p,co[P:],next_law(d,B@t*w),1,0,h,d["xyz"])["score"]
    fd=(move(1.e-7)-move(-1.e-7))/2.e-7
    def rel(x,y):return np.linalg.norm(x-y)/(1.e-12+np.linalg.norm(y))
    err=[rel(j@v,diff),rel(out["J"]@t.ravel(),fd)]
    # Without shaping, return the exact previous impulse predictions and peak constraints.
    p=model_vector(g,z,0)
    ctrl=forecast_native(p,co[P:],next_law(d),1,48,h,d["xyz"],B)
    before=expansion_plan(d,co,p[:109],h,B)
    for a,b in zip(("score","J","region"),before):np.testing.assert_allclose(ctrl[a],b,atol=1.e-9,rtol=1.e-9)
    a=encode(d,filter_bank(d,co,g))
    assert a["feat"].shape==(3,6,180)
    return np.asarray(err)
