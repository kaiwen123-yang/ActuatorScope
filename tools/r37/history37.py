"""Retrospective diagnostics: only visible, previously used development records."""
import sys
import numpy as np
from base37 import RUN, D, sha, get, load, rms, write, digest_arrays


def history():
    root = RUN/'p1t'
    results = {}
    for k in ('rest24','rest60','rest92','rest99','sticky','idle_j','idle_k','idle_f','idle_all'):
        path = root/'raw'/(k+'.npz')
        assert sha(path)==get(path.with_suffix('.json'))['sha']
        z = load(path)
        u,rx = z['commands'],z['rx']
        signal = (rx[::2]!=rx[1::2]).any(-1)
        before = signal[:,:155].any(1)
        after = ~before & signal.any(1)
        paired = k.startswith('rest') or k=='sticky'
        row = dict(n=len(before),visible_before=int(sum(before)),only_restart=int(sum(after)),
                   identical=int((~signal.any(1)).sum()))
        if paired:
            i = (u[::2]!=u[1::2]).argmax(-1)
            assert i.min()==i.max()
            row['first_pulse']=int(i.min())
        else:
            np.testing.assert_array_equal(u[::2],u[1::2])
        def effect(y):
            d = 1000*(y[:,2,1:4,:,3].astype('d')-y[:,2,:1,:,3].astype('d'))
            return d[1::2]-d[::2] if paired else d[1::2]
        real = effect(z['truth'])
        row['actual_rms_mrad']=float(rms(real,(-2,-1)).mean())
        for m in ['joint','equal','gru','norest','nochart','unpaired']:
            values = []
            for f in sorted((root/'forecasts').glob(m+'_28_*/'+k+'.npz')):
                assert sha(f)==get(f.parent/'receipt.json')['hashes'][k]
                y = effect(load(f,'y')['y'])
                err = rms(y-real,(-2,-1))
                values.append([err.mean(),rms(y,(-2,-1)).mean(),(err>rms(real,(-2,-1))).mean(),
                               *([] if paired else [err[before].mean(),err[after].mean()])])
            row[m] = dict(seeds=len(values),metrics=np.mean(values,0).tolist())
        results[k] = row
    write(D/'results'/'history.json',results)
    print('HISTORY',results['rest99'],results['idle_j'])


def telemetry():
    out = {}
    windows = {}
    for key,count in [('K',6),('H_train',96),('H_validation',12)]:
        path = RUN/'data'/(key+'.npz')
        z = load(path,'x','y','u','rec')
        x,y,u,idx = (z[t] for t in ['x','y','u','rec'])
        records = np.unique(idx)
        assert len(records)==count and all(np.isfinite(v).all() for v in z.values())
        assert y.shape[1:]==(1 if key=='K' else 6,2)
        # y = next angle minus target, next current minus previous measurement.
        a = np.stack([abs(y[...,0])*1000,abs(y[...,1])],-1)
        per_rec = np.array([a[idx==j].mean(0) for j in records])
        windows[key] = {digest_arrays(x[i],u[i]) for i in range(len(x))}
        out[key] = dict(records=count,windows=len(a),axes=a.shape[1],source_sha256=sha(path),
                        unique_observed_windows=len(windows[key]),nominal_dt=np.unique(u[...,3]).tolist(),
                        per_axis_baseline_mrad_A=per_rec.mean(0).tolist(),
                        window_mean_mrad_A=a.mean((0,1)).tolist(),
                        record_mean_mrad_A=per_rec.mean((0,1)).tolist())
    out['exact_shared_H_inputs'] = len(windows['H_train'] & windows['H_validation'])
    write(D/'results'/'telemetry.json',out)
    print('TELEMETRY',out)


if __name__=='__main__':
    {'history':history,'telemetry':telemetry}[sys.argv[1]]()
