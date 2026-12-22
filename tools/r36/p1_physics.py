"""Non-neural P1 comparators on identical calibration traces. CPU only."""
import numpy as np
from scipy.special import softmax,ndtr
import p1_data as p

def grid_mass(x,w):
    # Preserve means via linear binning on the same grid as the neural estimate.
    n=len(x);ind=x.clip(0.,1.)*100
    i=ind.astype(int).clip(0,99)
    a=ind-i
    grid=np.zeros((n,101))
    rows=np.arange(n)[:,None]
    for j,v in [(0,1.-a),(1,a)]:
        np.add.at(grid,(rows,i+j),w*v)
    return grid

def regressor(z,feat,w,mu,var,reg):
    Z=z[:,:8];v=z[:,8]
    RHS=Z.transpose(0,2,1)*w[:,None]
    H=RHS@Z+np.diag(reg)
    beta=np.linalg.solve(H,RHS)@mu[...,None]
    fit=(Z@beta)[:,:,0]
    pred=(v[:,None]@beta)[:,0,0]
    # Gaussian working likelihood with heteroscedastic log-rate error.
    evidence=-.5*((w*(mu-fit)**2).sum(1)+
             ((beta[:,:,0]**2)*reg).sum(1)+np.linalg.slogdet(H)[1]-np.log(reg).sum())
    sd=np.sqrt((v[:,None]@np.linalg.solve(H,v[...,None]))[:,0,0])
    return pred,sd,evidence

def physical(ctx,profile,ev):
    # No trajectory truth, latent rates, phase after cut or law identifier.
    n=len(ctx);duration=ctx[:,8,3].astype(float)+1.
    s=ctx[:,:,:3].astype(float)
    basis=p.covariates(s)
    w=ev[:,:8,3].astype(float)*12.5
    mu=ev[:,:8,0].astype(float)
    var=ev[:,:8,1].astype(float)**2
    w2=1./(.025+var)
    result={}
    def point(z):
        return grid_mass(z[:,None],np.ones((n,1)))
    ones=np.ones(n)
    result['erased']=point(0*ones)
    result['held']=point(ones)
    like=profile.astype(float).sum(1)
    candidates=np.exp(-duration[:,None]*p.RATE)
    result['constant']=point(candidates[np.arange(n),like.argmax(1)])
    result['const_post']=grid_mass(candidates,softmax(like,1))
    result['wls']=point(np.exp(-duration*np.exp(ev[:,8,6].clip(-7,3))))
    distance=((s[:,:8]-s[:,8:])**2).sum(2)
    weights=softmax(-distance/.6+np.log(w),axis=1)
    result['local']=grid_mass(np.exp(-duration[:,None]*np.exp(mu)),weights)
    # Discrete quadrature for three nested context regressions with model averaging.
    fits=[regressor(basis[:,:,:len(reg)],None,w2,mu,var,np.array(reg))
          for reg in ([.1],[.1,3.,5.,16.],[.1,3.,5.,16.,5.,8.,15.])]
    mass=softmax(np.stack([f[2]for f in fits],1),1)
    offsets,ww=np.polynomial.hermite.hermgauss(17)
    post=[]
    for i,(m,sd,score) in enumerate(fits):
        sample=(m[:,None]+2**.5*sd[:,None]*offsets).clip(-7,3)
        post.append(grid_mass(np.exp(-duration[:,None]*np.exp(sample)),
                              np.broadcast_to(ww/np.sqrt(np.pi),sample.shape)))
    result['affine']=post[1];result['rich']=post[2]
    result['model_avg']=(np.stack(post,1)*mass[:,:,None]).sum(1)
    # No slip identified by any trial: retain the physical zero-rate explanation.
    certain=(profile[:,:,0].min(1)>-1.e-4)
    for k in ['wls','local','affine','rich','model_avg']:
        result[k][certain]=result['held'][certain]
    for v in result.values():np.testing.assert_allclose(v.sum(1),1.,atol=1.e-6)
    return result
def generate(tag):
    f=p.read(tag)
    result=physical(f['context'],f['profile'],f['evidence'])
    p.co.save(p.HOME/'pred'/('phys_'+tag+'.npz'),
        sig=np.array([p.hashfile(__file__),p.hashfile(p.manifest(tag))]),**result)
    return tag
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(10)as pool:
        print(list(pool.map(generate,['valid',*p.EVAL,*p.STRESS])))
