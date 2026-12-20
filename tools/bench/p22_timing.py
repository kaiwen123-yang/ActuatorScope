"""Make discrete timing masks from an offline, verified 50 Hz status record.
No absolute clock, serial number, configuration or CAN payload leaves this script.
"""
import csv
from pathlib import Path
import sys
import hashlib
import numpy as np


def build(rows):
    stamps=np.asarray([int(r["elapsed_us"]) for r in rows],np.int64)
    if len(stamps)!=3000 or not np.all((np.diff(stamps)>19000)&(np.diff(stamps)<21000)):
        raise ValueError("requires the recorded 3000 consecutive 50 Hz status timestamps")
    t=stamps.reshape(250,12)
    d=t-t[:,0:1]-np.arange(12)*20000
    delta=d-d.min(axis=1,keepdims=True)
    assert delta.min()==0 and delta.max()<1000
    # Synthetic phase stratified in one 1 ms bin. Six whole blocks are reused.
    rng=np.random.default_rng(220033)
    ids=rng.permutation(np.arange(256)%250)
    phase=((rng.permutation(256)+.5)*1000/256).astype(int)[:,None]
    mask=((delta[ids]+phase)//1000).astype("u1")
    assert np.isin(mask,(0,1)).all()
    return mask


if __name__=="__main__":
    with Path(sys.argv[1]).open(encoding="utf8") as f:
        masks=build(list(csv.DictReader(f)))
    data=masks.tobytes()
    path=Path(sys.argv[2])
    if not path.exists():
        path.write_bytes(data)
    assert path.read_bytes()==data
    print(hashlib.sha256(data).hexdigest(),masks.sum(),masks.any(1).sum(),len(np.unique(masks,axis=0)))
