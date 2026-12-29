"""Map the realized observer innovations to a bounded posterior correction input.
No pose-specific information from held-out futures or plant labels.
"""
from dx_online import *
EFILES=OBSFILES+("dx_evidence.py","mx_dxdata.py","mx_dxobs.py",DIR/"dxobs/summary/done.json")

def information(geo,co,d,o,refresh=5):
    j=int(o["score"][-1].argmin())
    return prepare_stage(geo,co,schedule_open(d["u"][:P]),o["codes"][-2,j],j,P,refresh)

def inputs_for_update(d,o,factorization):
    # Factorization is the one computed just before t=700, available at no new history fit.
    j=int(o["score"][-1].argmin())
    z=o["codes"][-1,j]
    y,A,V,prior,t=factorization
    n=len(prior)
    assert n==SIZE[j]and t==P
    mask=np.arange(49)<n
    # Symmetric posterior root. Unlike a diagonal weight it preserves the cross-axis null space.
    ev,U=np.linalg.eigh((V+V.T)*.5)
    assert ev.min()>-1.e-8
    base=np.zeros((49,49))
    base[:n,:n]=(U*np.sqrt(np.maximum(0.,ev)))@U.T
    previous=np.zeros(49)
    previous[:n]=prior
    e=o["ev"][j]
    p=d["obs"]
    q=d["q"]
    g0=p[0,6:]
    cmd=d["u"][:P]-q
    current=p[1:,6:]-g0
    angle=p[1:,:6]-q
    vel=np.diff(p[:,:6],axis=0)
    di=np.diff(p[:,6:],axis=0)
    du=np.diff(cmd,axis=0,prepend=np.zeros((1,6)))
    innovations=(p[1:]-y)/TOL
    local=[]
    for pair in (o["res"][j],innovations):
        local.extend([pair[:,:6].T,pair[:,6:].T])
    for a in (cmd/.045,du/.012,current/.50,angle/.03,vel/.01,di/.20,(cmd-angle)/.02):
        local.append(a.T)
    for a in (o["tail"][:,j,0],o["tail"][:,j,1]):
        local.extend((a[:,:6].T,a[:,6:].T))
    for a in (z,previous,e[:,0]*2,e[:,1]*3.,e[:,2]*.25,e[:,3]*3.):
        local.append(a[1:].reshape(8,6).T)
    local.extend([np.eye(6),q[:,None],g0[:,None]*.2])
    global0=np.r_[q,g0*.2,d["m0"],o["codes"][:,j,0],np.eye(4)[j],e[0],
                  np.log1p(o["score"]*.01).ravel(),np.log1p(np.mean(innovations**2))]
    features=np.column_stack(local+[np.tile(global0,(6,1))])
    return dict(features=features.clip(-10.,10.),z=z,root=base,mask=mask.astype(float))

def maker(raw,d):
    j=int(raw["score"][-1].argmin())
    geo=Geometry(d["q"])
    co=compile_geo(d)
    f=information(geo,co,d,raw)
    x=inputs_for_update(d,raw,f)
    np.testing.assert_allclose(np.sqrt(np.diag(x["root"]@x["root"].T)),raw["ev"][j,:,0],atol=1.e-7)
    return x
