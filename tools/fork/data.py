"""Only visible packets and predictions are used to prepare neural inputs."""
import json
import numpy as np
import torch

from p11_family import WORK, load, digest

FIELDS = ("rx","f80","state","prior","innovation","A","B","events","base")


def arrays(split):
    rx = load(split)["rx"][:,-120:]
    tape = WORK/f"{split}_physics.npz"
    meta = json.loads(tape.with_suffix(".done").read_text())
    assert meta["data"]==digest(WORK/(split+".npz")) and meta["output"]==digest(tape)
    with np.load(tape) as a, np.load(WORK/f"{split}_wide.npz") as old:
        s = a["state"]/np.array([.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])
        # FIFO from each hypothesis is inherited. Normalize without dataset statistics.
        return tuple(np.ascontiguousarray(x,"f") for x in (
            rx, old["f80"], s, a["score"][:,:4], a["innovation"], a["A"], a["B"],
            a["events"], 1000*a["base"][:,:4]))


def tensors(split,device,labels=False):
    data = tuple(torch.from_numpy(a).to(device) for a in arrays(split))
    if labels:
        if split not in ("train","pilot","validation"):
            raise ValueError("no calibration targets for training")
        with np.load(WORK/f"{split}.npz") as inp:
            data += (torch.tensor(inp["labels"]*1000,device=device,dtype=torch.float32),)
    return data


def stream(events,capacity=120):
    # Exact rolling-window cache; rebuild attention over the retained packets.
    cache = []
    for event in events.unbind(1):
        cache.append(event)
        if len(cache)>capacity:
            cache.pop(0)
        if len(cache)==capacity:
            yield torch.stack(cache,1)
