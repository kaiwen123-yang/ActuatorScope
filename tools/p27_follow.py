"""No retuning on the first P27 root. Additional training has the frozen P26 prior."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse
import torch
import p26_repeat as rep
import p26_core as core
import p25_prepare as prep
from p19_bench import digest
import p27_train as train
from p27_model import ActionWorld,array,teacher,SEEDS

SEED=27122103
NEW={"locked_no_action":"no_action","locked_no_event":"no_event"}


class FrozenControl(ActionWorld):
    def infer_history(self,h,locked=None):
        if locked is None or locked.requires_grad:
            raise ValueError("an immutable teacher distribution is mandatory")
        _,z,seq,summary=super().infer_history(h)
        return locked,z,seq,summary

    def forward(self,h,actions,locked=None):
        result=super().forward(h,actions,locked)
        assert torch.equal(result[0],locked)
        return result


def make(task):
    rep.SEED=SEED
    return rep.prepare(task)


def generate(dst,jobs):
    for view in rep.PANELS:
        part=dst/view
        (part/"fresh").mkdir(exist_ok=True,parents=True)
        (part/"bank").mkdir(exist_ok=True)
        prep.f.r.build(part/"fresh",True)
        prep.pc.native(part/"fresh")
        prep.pc.native(part)
        core.library(part)
    starts=list(range(0,256,32))
    with ProcessPoolExecutor(jobs) as pool:
        assert list(pool.map(make,[(dst,i) for i in starts]))==starts
    print("PASS additional root",SEED)


def train_extra(root,d,worker):
    train.configure(5101)
    mode,seed=[(k,s) for k in NEW for s in SEEDS][worker]
    code={**train.SCRIPTS,Path(__file__).name:digest(Path(__file__))}
    datasets=array(root,d)
    with patch.multiple(train,ActionWorld=lambda k:FrozenControl(NEW[k]),SCRIPTS=code,
                        teacher=lambda r,k,s:teacher(r,"locked",s)):
        train.fit(root,d,datasets,mode,seed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("d",type=Path)
    p.add_argument("--worker",type=int,choices=range(6));p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    if a.worker is None:generate(a.d/"follow",a.jobs)
    else:train_extra(a.root,a.d,a.worker)
