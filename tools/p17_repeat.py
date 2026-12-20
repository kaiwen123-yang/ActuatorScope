"""Fixed fresh development replicate registered in 94a9c19. No threshold search."""
import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
from p17_drive import OUT, WORK, PANELS, sample, build, hash_file, config

FRESH = {"normal": (17122001,512,1.,1.), "shift": (17122001,512,1.30,1.25)}
CACHE = WORK/"repeat"
THRESHOLD = .25


def cfg():
    return dict(root=17122001,parents=512,conditions=list(FRESH),threshold=THRESHOLD,
                registered="94a9c19de896d22ffca445c35d09ae8ff109e726",
                code=hash_file(Path(__file__)),baseline=config())


def control(e,rx,plan,gain,ref,pre,method,step):
    from p16_shadow import rt
    packet=rt.packets(rx[200:],40)
    last=0
    a,b,c=np.empty((49,200)),np.empty((4,16)),np.empty(4)
    choices=[]
    values=[]
    with rt.Observer(e,rx[:200],plan,gain,ref,pre,cut=200,signed=False,events=False) as m:
        assert e.lib.drive17_init(m.ptr,packet.ctypes.data,method)==(200 if method==0 else 240)
        for t in range(0,200,17):
            j=e.lib.drive17_next(m.ptr,t,last,packet.ctypes.data,method,a.ctypes.data,
                                 b.ctypes.data,c.ctypes.data)
            assert 0<=j<49
            if t==0:
                m.ready=True
                f=m.features()
                r=(np.sqrt(1.+(f["innovation"]/3.)**2)-1.).mean((1,2))
                loss=f["weight"]@r
                assert np.isfinite(loss) and loss>=0
            last=j//7
            choices.append(last)
            raw,y=step(last)
            values.append(y)
            packet=rt.packets(raw,len(raw))
    return choices,np.concatenate(values),loss


def run(e,panel,i):
    from p16_shadow import SelectedPlant,replay
    start=monotonic()
    with patch.dict(PANELS,FRESH):
        d,u,s,z,digest=sample(panel,i)
    action=np.empty((64,2,12),np.uint8)
    y=np.empty((64,2,200))
    residual=np.empty((64,2))
    for k in range(64):
        for j,method in enumerate((0,4)):
            obj=SelectedPlant(d,k)
            obj.source,obj.noise=s[k],z[k]
            obj.stale=np.diff(s[k],prepend=-1)==0
            obj.stale[:3],obj.stale[3]=True,False
            args=(d[h][k] for h in ("rx","plan","gain","ref"))
            action[k,j],y[k,j],residual[k,j]=control(e,*args,u[k],method,obj.step)
    use=residual[:,1]<=THRESHOLD*residual[:,0]
    # Independent reintegration includes the entire selected controller, never a splice.
    ids=np.arange(64)
    chosen=action[ids,use.astype(int)]
    test=replay(d,np.concatenate([action,chosen[:,None]],1))
    np.testing.assert_array_equal(test[:,:2],y)
    np.testing.assert_array_equal(test[:,2],y[ids,use.astype(int)])
    cost=1000*np.sqrt(((test-d["ref"][:,None])**2).mean(-1))
    print(panel,i,"PASS",round(monotonic()-start,2),flush=True)
    return dict(cost=cost,action=action,loss=residual,inputs=np.array([digest]))


def part(panel,i,e=None):
    path=CACHE/f"{panel}_{i}.npz"
    meta=path.with_suffix(".json")
    info=dict(config=cfg(),panel=panel,offset=i)
    if not meta.exists() and e is not None:
        values=run(e,panel,i)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,**values)
        path.with_suffix(".tmp").replace(path)
        meta.write_text(json.dumps(dict(info,sha=hash_file(path))))
    assert json.loads(meta.read_text())==dict(info,sha=hash_file(path))
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--collect",action="store_true")
    args=cli.parse_args()
    if args.collect:
        result={}
        for panel in FRESH:
            parts=[part(panel,i) for i in range(0,512,8)]
            for k in parts[0]:
                result[panel+"_"+k]=np.concatenate([v[k] for v in parts])
        np.testing.assert_array_equal(result["normal_inputs"],result["shift_inputs"])
        dest=OUT/"p17_repeat.npz"
        np.savez_compressed(dest,**result)
        dest.with_suffix(".json").write_text(json.dumps(dict(cfg(),sha=hash_file(dest)),
                                              sort_keys=True,indent=2)+"\n")
        print("PASS 128 blocks")
    else:
        assert 0<=args.worker<args.jobs
        CACHE.mkdir(exist_ok=True,parents=True)
        e=build()
        for panel,i in [(p,i) for i in range(0,512,8) for p in FRESH][args.worker::args.jobs]:
            part(panel,i,e)
