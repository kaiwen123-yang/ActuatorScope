"""Simulation only. Balanced perturbation directions on the already opened P08H/N parents.

Call from folder with tools/p09_saturation.py and results/p08_*.csv.
Uses NumPy. Pass --write once to emit derived summary. No hardware I/O.
"""
import argparse
import csv
import io
import numpy as np
from p09_saturation import OUT, prepare, plant, require, digest

DEST=OUT/'p09_menu_rank.csv'

def evaluate(tag, seed):
    rows, same, strong, cmd, ref, ratio, hz, limit=prepare(tag,seed)
    # Keep original float32 pulse samples exactly. For shifted pulses use the
    # stored float32 base, add ideal unrounded perturbation, cast to float32.
    pulse=np.array([.5,1,.5]+[0.]*9)
    t=np.arange(200)//17
    alphas=np.array([1,-1,3,-3,5,-5])
    amp=np.array([float(r['pulse_rad']) for r in rows])
    u=np.repeat(cmd[:,:,:1],19,axis=-1)
    u[:,:,:7]=cmd
    for shift in (1,2):
        du=np.roll(pulse,3*shift)[t,None,None]*amp[None,:,None]*alphas[None,None,:]
        s=1+shift*6
        u[600:,:,s:s+6]=(u[600:,:,:1]+du).astype('f')
        k0=600+51*shift
        require((u[:k0,:,s:s+6]==u[:k0,:,:1]).all(),'perturbed common command')
    q,raw,voltage,cut=plant(u,ratio,hz,limit)
    for i,r in enumerate(rows):
        require(digest(q[:,i,:7])==r['q_sha256'],'failed original trajectory digest')
    require(np.array_equal(same,(cut[:,:128]==cut[:,128:]).all(0)),'cut mismatch')
    for s in (1,2):
        prefix=51*s+1
        require((q[:prefix,:,1+6*s:7+6*s]==q[:prefix,:,:1]).all(),'response before command')
    q=q.astype(float)*1000
    cost=np.sqrt(np.mean((q-1000*ref[:,:,None])**2,axis=0))
    # Each parent uses every assignment once. Group rotations are dependent.
    one=np.array([[1+6*k+j for j in range(6)] for k in range(3)])
    three=np.array([[1+6*k+2*((k+i)%3)+s for k in range(3) for s in (0,1)] for i in range(3)])
    require(sorted(one.ravel())==sorted(three.ravel())==list(range(1,19)),'menu mismatch')
    output=[]
    for rank,menu in [(1,one),(3,three)]:
        indices=np.column_stack([np.zeros(3,dtype=int),menu])
        # Shape [2 plants, 128 preloads, 3 rotations, 7 choices].
        costs=cost[:,indices].reshape(2,128,3,7)
        opt=costs.min(-1)
        choose=costs.argmin(-1)
        changed=choose[0]!=choose[1]
        regret=(costs-opt[...,None]).mean(0).min(-1)
        regret2=(costs-opt[...,None]).max(0).min(-1)
        gain=(costs[:,:,:,0]-opt).mean(0)
        effect=q[:,:,1:]-q[:,:,:1]
        half=.5*np.sqrt(np.mean((effect[:,:128]-effect[:,128:])**2,axis=0))
        for group in (False,True):
            ix=strong[:128]==group
            require((same[ix]==(not group)).all(),'unexpected group')
            mats=(u[600:,:,menu]-u[600:,:,:1,None])/amp[None,:,None,None]
            s=np.linalg.svd(mats.transpose(1,2,0,3),compute_uv=False)
            require(((s>1e-5*s[...,:1]).sum(-1)==rank).all(),'wrong action rank')
            require(np.allclose((s**2).sum(-1),1785,rtol=1e-6),'unequal energy')
            c=changed[ix]
            output.append(dict(panel=tag,strong=int(group),design_rank=rank,
                parents=32,pairs=64,rotations=3,paired_choices=int(c.size),
                winner_switches=int(c.sum()),pairs_ever_switching=int(c.any(-1).sum()),
                parents_ever_switching=int(c.reshape(32,2,3).any((1,2)).sum()),
                half_distance_mrad=half[ix].mean(),
                mean_min_pair_regret_mrad=regret[ix].mean(),
                worst_min_pair_regret_mrad=regret[ix].max(),
                mean_deterministic_minimax_mrad=regret2[ix].mean(),
                mean_oracle_gain_mrad=gain[ix].mean()))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    records=evaluate('hidden',881216)+evaluate('repeat',881221)
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    for row in records:
        writer.writerow({k:format(v,'.10g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    if args.write:
        DEST.write_bytes(buffer.getvalue().encode('utf-8'))
    require(DEST.read_text(encoding='utf-8')==buffer.getvalue(),'summary mismatch')
    print(buffer.getvalue())
