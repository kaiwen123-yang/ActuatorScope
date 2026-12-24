"""Held-out controllers on RK4 plants. Forecast programs have no dependency on this module."""
import sys
import numpy as np
from base37 import D, SIGMA, get, load, save, write, sha, sign, digest_arrays
import laws37 as laws
from draw37 import basic_paths, SET, P2, duplicate
from plant37 import propagate, receive


def execute(tag,h=50,sub=4,cap=None):
    visible,teacher=basic_paths(tag)
    rec=get(D/'meta'/f'{tag}.raw.json')
    assert sha(visible)==rec['visible'] and sha(teacher)==rec['teacher']
    data=load(visible,'rx','commands')
    src=load(teacher,'end','param')
    N,L=data['commands'].shape
    n=N if cap is None else cap
    seed=SET[tag][0]
    ref=laws.references(tag,N,h)[:n]
    rng=np.random.default_rng([seed,3716])
    noise=duplicate(rng.normal(size=(N//2,h,3))*SIGMA)[:n]
    if sub!=4:
        # Reintegrate the prefix too. Keep simulated future sensor error draws paired.
        state,history,_=propagate(src['param'][:n],data['commands'][:n],sub=sub)
        gap=float(abs(state-src['end'][:n]).max())
    else:
        state=src['end'][:n]
        gap=0.
    m=len(laws.HELD)
    params=np.repeat(src['param'][:n],m,axis=0)
    x=np.repeat(state,m,axis=0)
    previous=np.repeat(data['commands'][:n,-1:],m,axis=1)
    obs=np.repeat(data['rx'][:n,-1:, :],m,axis=1)
    integral=np.zeros_like(previous)
    sequence=np.empty((n,m,h,7))
    extra=np.empty((n,m,h,6))
    for j in range(h):
        # Laws are re-evaluated on their own virtual sensor stream independently of the predictor.
        action=np.empty_like(previous)
        for k,law in enumerate(laws.HELD):
            action[:,k],integral[:,k]=laws.reference_action(
                law,obs[:,k],ref[:,j],integral[:,k],previous[:,k])
        x,w,cost=propagate(params,action.reshape(n*m,1),x,previous.flatten(),L+j,sub,True)
        w=w.reshape(n,m,10)
        sequence[:,:,j,0]=action
        sequence[:,:,j,1:]=w[...,:6]
        extra[:,:,j]=cost.reshape(n,m,6)
        obs=receive(w,noise[:,None,j])
        previous=action
    assert np.isfinite(sequence).all() and np.isfinite(extra).all()
    return dict(sequence=sequence,dense=extra,ref=ref),gap


def one(tag):
    assert tag in P2
    root=D/'p2'
    f=root/(tag+'.npz')
    before={}
    for name in ['anchor_0','map_0','cloud_0','pooled_0',
                 *[f'{k}_{s}' for k in ['joint','equal','gru'] for s in (5011,5012,5013)]]:
        p=D/'forecasts'/name/(tag+'.npz')
        expected=get(D/'meta'/('locked_'+name+'.json'))['files'][tag]
        assert sha(p)==expected
        before[name]=expected
    data,gap=execute(tag)
    check={}
    for name in before:
        p=D/'forecasts'/name/(tag+'.npz')
        pred=load(p,'sequence')['sequence']
        assert get(p.with_suffix('.json'))['reference']==digest_arrays(data['ref'])
        check[name]=float(abs(pred[:,:,:,0,0]-data['sequence'][:,:,None,0,0]).max())
        assert check[name]<1e-6
    if tag=='future':
        np.testing.assert_array_equal(data['sequence'][::2,:,0,0],data['sequence'][1::2,:,0,0])
    fine,fine_gap=execute(tag,sub=8,cap=64)
    drift=abs(fine['sequence']-data['sequence'][:64]).max((0,1,2))
    save(f,**data)
    write(f.with_suffix('.json'),dict(tag=tag,n=len(data['ref']),sha=sha(f),locked=before,
          max_first_gap=check,substep8_prefix_max=fine_gap,substep8_max_by_field=drift.tolist(),
          source=sign(__file__,laws.__file__)))
    print('independent',tag,len(data['ref']),max(check.values()),flush=True)


if __name__=='__main__':
    one(sys.argv[1])
