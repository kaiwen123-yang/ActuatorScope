"""48-packet grey-box calibration shared by all controller and learning comparisons."""
import time
import sys
import numpy as np
import torch

from base37 import D, LEGACY, get, load, save, write, sha, sign
from draw37 import SET, basic_paths
import p1t_motor as motor


def calibration(u,rx):
    # Deduplicate only exactly equal visible inputs. No label or twin identity is required.
    a=np.concatenate((u[:,:48,None],rx[:,:48]),2).reshape(len(u),-1)
    _,ix,back=np.unique(a,axis=0,return_index=True,return_inverse=True)
    seq=u[ix,:48].copy()
    packets=rx[ix,:48].copy()
    # R36 candidate fitting may be sensitive to batch geometry. Use 512 independent rows.
    blocks=[]
    for i in range(0,len(seq),512):
        j=np.minimum(np.arange(i,i+512),len(seq)-1)
        st=motor.fit.bank.calibrate(seq[j],packets[j])
        z=motor.refine(st,seq[j],packets[j])
        blocks.append({k:v[:min(512,len(seq)-i)] for k,v in z.items()})
    return {k:np.concatenate([z[k]for z in blocks],0)[back] for k in blocks[0]}


def path(tag):
    return D/'p1'/(tag+'.fit.npz')


def compute(tag):
    file=path(tag)
    meta=file.with_suffix('.json')
    visible=basic_paths(tag)[0]
    source=get(D/'meta'/(tag+'.raw.json'))
    assert sha(visible)==source['visible']
    version=sign(__file__,motor.__file__,motor.fit.bank.__file__,motor.fit.__file__)
    if meta.is_file():
        old=get(meta)
        assert old['visible']==source['visible'] and old['sha']==sha(file) and old['code']==version
        return
    start=time.perf_counter()
    a=load(visible,'commands','rx')
    data=calibration(a['commands'],a['rx'])
    for v in data.values():
        assert np.isfinite(v).all()
        np.testing.assert_array_equal(v[::2],v[1::2])
    assert np.all(data['score']<=data['old']+1e-5)
    save(file,**data)
    write(meta,dict(code=version,visible=source['visible'],sha=sha(file),
                    elapsed=time.perf_counter()-start,parents=SET[tag][1],
                    median_fit=float(np.median(data['score'])),median_old=float(np.median(data['old'])),
                    peak_allocated=int(torch.cuda.max_memory_allocated())))
    print('calibrated',tag,round(time.perf_counter()-start,2),time.strftime('%T'),flush=True)


if __name__=='__main__':
    motor.setup()
    for k in sys.argv[1:]:
        compute(k)
