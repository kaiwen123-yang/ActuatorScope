"""Lock nominal B forecasts on all required roots without importing the scoring object."""
from pathlib import Path
import sys
import time
import torch
from base37 import D, get, write, sha, sign, TOP
from draw37 import P1,P2
import learn37 as tr
import feedback37 as fb


def lock(mode,seed,dim=576):
    tr.setup(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tag=tr.key(mode,seed,dim=dim)
    model=tr.load_model(tag)
    mark=get(tr.LOGS/(tag+'.json'))
    assert mark['recipe']['version']==sign(tr.__file__,tr.model.__file__,tr.loss.__file__)
    start=time.perf_counter()
    tr.verify(model,tr.data('pilot'))
    model.eval()
    src=sign(__file__,fb.__file__,fb.laws.__file__,tr.model.__file__)
    src['weight']=mark['sha']
    label=mode if dim==576 else mode+str(dim)
    files={k:fb.predict(label,model,seed,k,src,batch=128 if mode=='direct37' else 256)
           for k in [*P2,*P1]}
    write(D/'meta'/f'locked_{label}_{seed}.json',
          dict(files=files,source=src,seconds=time.perf_counter()-start))


if __name__=='__main__':
    lock(sys.argv[1],*map(int,sys.argv[2:]))
