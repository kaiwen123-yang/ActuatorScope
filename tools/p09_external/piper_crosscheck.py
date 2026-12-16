#!/usr/bin/env python3
"""Read fixed public PiPER-L snapshots. Run exploratory 40-row prediction tests.
Python 3.10+, NumPy. No robot API, no PyTorch and no execution of pickle.
Run with --fetch for the three scored files. Optional --include-aux also verifies
a fourth PiPER candidate of uncertain origin and Z1, neither used for scoring.
For offline use put named files in --data and omit --fetch.
"""
import argparse, csv, hashlib, io, pickletools, urllib.request, zipfile
from pathlib import Path
import numpy as np
ROOT = 'https://raw.githubusercontent.com/iit-DLSLab/sim2real-robot-identification/'
SOURCES = {
    'A': ('piper_72288db.pt','72288dbef3f13ad9d9be2931643ae5e6b344830e','piper_l/traj_0.pt','c8d1a211e0427bd4df388440354919f2cb6f074dee5a809f4c62a62a3e5fe967',4704),
    'B': ('piper_ea7477b.pt','ea7477bf3fa25a826e155f267030178face5a5bd','piper_l/traj_0.pt','331f0ae57045a24fa537835f9f51cb85933b56e113540bf9022168f6c8c77791',4697),
    'C': ('piper_l.pt','ec7760836b8e81a6e76f9a557728f448fea8ca5d','piper_l/trajectory_1.pt','833c992b1ffd30e62723684e69f403420b3e2439caf6f343c99e70ba8ae9706b',4701),
    'D': ('piper_633890c.pt','633890c4f05cdbbe450f50bc238f3aebac105c66','piper_l/traj_0.pt','2078319c109e995e24ed98f14cb70d3157b3374dfc57241e5a764d028855980d',4702),
    'Z': ('z1.pt','ec7760836b8e81a6e76f9a557728f448fea8ca5d','z1/traj_0.pt','a1020afada90eac000aecfa3e8f4e6a57fb2b86a7e3f34e552c1f489ca6d2518',4700)
}
def verify(cond, what):
    if not cond:
        raise ValueError(what)

def load_one(label, folder, fetch):
    fname, rev, suffix, expected, n = SOURCES[label]
    fp = folder / fname
    url = ROOT + rev + '/datasets/' + suffix
    save = (not fp.exists() and fetch)
    if save:
        with urllib.request.urlopen(url, timeout=90) as r:
            data = r.read(1000000)
    else:
        data = fp.read_bytes()
    verify(hashlib.sha256(data).hexdigest() == expected, 'SHA256 mismatch: '+fname)
    if save:
        folder.mkdir(parents=True, exist_ok=True)
        with fp.open('xb') as f:
            f.write(data)
    # Storage order manually checked with pickletools for these exact five SHA256s.
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        verify(z.testzip() is None, 'zip CRC')
        prefix = z.namelist()[0].split('/')[0]
        raw = lambda k: z.read(prefix+'/'+k)
        strings = [v for op,v,_ in pickletools.genops(raw('data.pkl')) if op.name=='BINUNICODE']
        keys = ('time','dof_pos','dof_vel','des_dof_pos','des_dof_vel','des_dof_torque','kp','kd')
        verify(tuple(x for x in strings if x in keys) == keys, 'order')
        kp,kd = [np.frombuffer(v.encode('latin1'),'<f8') for v in strings if len(v)==56]
        t,q,v,g,gd,u = [np.frombuffer(raw('data/'+str(i)),'<f4').reshape(n,7 if i else 1).astype(float)
                        for i in range(6)]
    verify(all(np.isfinite(a).all() for a in (t,q,v,g,gd,u,kp,kd)), 'nonfinite')
    verify((np.diff(t[:,0])>0).all() and not gd.any(), 'time or desired speed')
    err = np.abs((g-q)*kp-v*kd-u).max()
    if label in 'ABC':
        verify(err < 2e-5, 'unexpected torque mismatch')
    s = np.linalg.svd(g[:,:6] - g[:,:6].mean(0),compute_uv=False)
    stats = dict(id=label,rows=n,synthetic_t_end=float(t[-1,0]),unique_six_axis_goals=len(np.unique(g[:,:6],axis=0)),
                 sv2_div_sv1=s[1]/s[0],repeated_full_q_and_v=int(np.all(np.diff(np.c_[q,v],axis=0)==0,axis=1).sum()),
                 max_abs_PD_discrepancy=err,kp=' '.join(map(str,kp)),kd=' '.join(map(str,kd)),
                 sha256=expected,url=url)
    return (q[:,:6],v[:,:6],g[:,:6]),stats

# h=1..10 spans 20..200 ms nominally. Hiding all but the permitted prefixes
# by construction makes each prediction invariant to subsequent changes.
hist = np.arange(-32,1,4)
def features(q,v,g,cuts,h):
    idx = cuts[:,None]+hist
    a,b,c = [arr[idx].transpose(0,2,1) for arr in (q,v,g)]
    D = np.concatenate([np.diff(a,axis=2),np.diff(c,axis=2)],axis=2)
    S = np.concatenate([D,a[:,:,-1:],(c-a)[:,:,-1:],b],axis=2)
    G = g[cuts[:,None]+np.arange(4,4*h,4)].transpose(0,2,1)-c[:,:,-1:]
    shift = g[cuts+4*(h-1)]-g[cuts]
    return dict(hold=np.zeros_like(shift),cv=(a[:,:,-1]-a[:,:,-5])*h/4,
                D=D,S=S,shift=shift,DG=np.concatenate([D,G],axis=2),SG=np.concatenate([S,G],axis=2))

def make_data(data,stride,check):
    q,v,g = data
    t = np.arange(32,len(q)-40,stride)
    f = [features(*data,t,h) for h in range(1,11)]
    if check:
        for h,block in enumerate(f,1):
            for j,k in enumerate(t):
                x = features(q[:k+1],v[:k+1],g[:k+4*(h-1)+1],np.array([k]),h)
                history = features(q[:k+1],v[:k+1],g[:k+1],np.array([k]),1)
                for key in block:
                    verify(np.array_equal(x[key][0],block[key][j]),'prefix test')
                for key in ('D','S'):
                    verify(np.array_equal(x[key],history[key]),'strict history')
    y = q[t[:,None]+np.arange(4,41,4)] - q[t,None,:]
    # Retrospective score-only subset. No future sample enters the predictor here.
    delta = np.diff(g[t[:,None]+np.arange(41),0],axis=1)
    reverse = (delta.min(1)<0) & (delta.max(1)>0)
    return t,f,y,reverse

def ridge(X,y,Z):
    # Fit one single-output ridge per axis and horizon. No tuning on other files.
    mu = X.mean(0)
    std = X.std(0)
    std[std<1e-12] = 1.
    X, Z = (X-mu)/std, (Z-mu)/std
    w = np.linalg.solve(X.T@X + np.eye(X.shape[1])*(len(y)*0.001),X.T@(y-y.mean()))
    return Z@w+y.mean()

def compare(train,test,tag):
    t,F,Y,_ = train
    s,K,U,reverse = test
    out = []
    for key in F[0]:
        pred = np.empty_like(U)
        for h in range(10):
            if key in ('hold','cv','shift'):
                pred[:,h] = K[h][key]
            else:
                for j in range(6):
                    pred[:,h,j] = ridge(F[h][key][:,j],Y[:,h,j],K[h][key][:,j])
        e = (pred-U)*1e3
        out.append(dict(train=tag[0],eval_file=tag[1],n_train=len(t),n_eval=len(s),method=key,
                        rmse_mrad=np.sqrt(np.mean(e**2)),end_mrad=np.sqrt(np.mean(e[:,-1]**2)),
                        n_reverse=int(reverse.sum()),reverse_rmse_mrad=np.sqrt(np.mean(e[reverse]**2)),
                        other_rmse_mrad=np.sqrt(np.mean(e[~reverse]**2)),
                        p95_window_mrad=np.percentile(np.sqrt(np.mean(e**2,axis=(1,2))),95)))
    return out

def histories(data,t,goals_only):
    q,v,g = data
    rows = g if goals_only else np.c_[q,g]
    return [e.tobytes() for e in rows[t[:,None]+hist]]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--include-aux',action='store_true')
    parser.add_argument('--data',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('piper_results'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data, stats, overlap, scores = {},[],[],[]
    for k in ('ABCDZ' if args.include_aux else 'ABC'):
        data[k],info = load_one(k,args.data,args.fetch)
        stats.append(info)
    tr = {k:make_data(data[k],4,False) for k in 'ABC'}
    ev = {k:make_data(data[k],40,True) for k in 'ABC'}
    for i,j in ('BC','CB','AB','BA','AC','CA'):
        for goals_only in (False,True):
            train = set(histories(data[i],tr[i][0],goals_only))
            test = histories(data[j],ev[j][0],goals_only)
            overlap.append(dict(train=i,eval_file=j,features='g' if goals_only else 'q_and_g',
                                eval_rows=len(test),identical_eval_histories=sum(x in train for x in test)))
        s = compare(tr[i],ev[j],i+j)
        scores.extend(s)
        print(i+'->'+j,' '.join('%s=%.3f'%(r['method'],r['rmse_mrad']) for r in s))
    for name,rows in [('audit',stats),('overlap',overlap),('scores',scores)]:
        with (args.out/('piper_'+name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
if __name__=='__main__':
    main()
