"""Audit paired decompositions with complete parents under the same update rule."""
from mx_touchpolicy import *
from mx_flow import write
from scipy.stats import t

def audit(path):
    for name in ("touch","calibrate","touchpolicy"):verify_graph(name,True)
    root=DIR/"touchpolicy"
    path.mkdir(exist_ok=False)
    lock=verify(root/"lock")
    receipt=lambda k:json.loads((root/k/"done.json").read_text())
    stamp=receipt("lock")["ended"]
    first=min(receipt("fresh"+str(i))["started"]for i in range(0,NEVAL,SIZE))
    assert stamp<=first
    locked=np.load(lock/"decisions.npz")
    z=np.stack([locked["active"],locked["robust"]])
    assert z.shape==(2,NEVAL*3)
    tests=np.concatenate([np.load(verify(root/f"fresh{i}")/"outcome.npz")["values"]
                       for i in range(0,NEVAL,SIZE)])
    x=tests.reshape(NEVAL,3,3,len(READS),3,2,len(KEYS))
    stats=[];strata=[]
    for k in (0,1,2):
        for i,v in enumerate(READS):
            for suffix in range(2):
                a=x[:,k,0,i,1,suffix]
                strata.append(dict(k=(600,900,1200)[k],read=v,branch=("carry","handover")[suffix],n=NEVAL,
                       all_N=a[:,0].mean(),last_N=a[:,3].mean(),worst_N=a[:,4].max(),
                       peak_N=a[:,4].mean(),post_peak_N=a[:,5].mean(),xy_mm=a[:,6].mean()))
    for m in range(3):
        a=x[:,:,0,3,m]
        for j in [0,1,2,4,5]:
            b=x[:,:,0,j,m]
            for f in ("all_N","post_N","peak_N","post_peak_N","xy_mm","estimated_F_N"):
                q=KEYS.index(f)
                v=a[:,:,:,q].mean((1,2));w=b[:,:,:,q].mean((1,2))
                d=v-w
                stats.append(dict(method=CSET[m],other=READS[j],metric=f,n=NEVAL,neural=v.mean(),
                       ref=w.mean(),diff=d.mean(),se=d.std(ddof=1)/np.sqrt(NEVAL),lower=int(np.sum(d<0)),
                       burden=np.mean(np.any(a[:,:,:,13:]>b[:,:,:,13:]+1.e-7,axis=-1))))
    for item in stats:
        band=t.ppf(1-.025/len(stats),NEVAL-1)*item["se"]
        item.update(low=item["diff"]-band,high=item["diff"]+band)
    report=verify(root/"summary")
    for source,dest in [(report/f"{k}.csv",path/f"mx_{k}.csv")for k in ("pressure","pressure_pairs","pressure_info")]+[
           (verify(DIR/"calibrate/summary")/"stiffness.csv",path/"mx_readout.csv")]:
        dest.write_bytes(source.read_bytes())
    export(path/"mx_scale_pairs.csv",stats)
    export(path/"mx_scale_cells.csv",strata)
    write(path/"mx_touch.json",dict(locked=stamp,first_execution=first,
        probe=np.bincount(z[0],minlength=3).tolist(),risk=np.bincount(z[1],minlength=3).tolist(),
        count=len(stats),selected=json.loads((report/"result.json").read_text())))
if __name__=="__main__":audit(Path(sys.argv[1]))
