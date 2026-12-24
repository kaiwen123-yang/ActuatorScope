"""Read signed development artifacts only. No model calls or new simulated outcomes."""
from pathlib import Path
import sys
import numpy as np

from base37 import RUN, D, LEGACY, get, sha, load, write, pair, rms, delta, metrics

ORIGINAL = 'normal heavy far up down friction spring joint rest24 rest60 rest92 sticky exact'.split()
EXTRA = 'clock combined idle_j idle_f idle_k idle_all rest99 unseen'.split()


def history(batch, tag):
    root = RUN / ('p1'+batch)
    is_u = batch == 'u'
    raw = root / ('evaluation910' if is_u else 'raw') / (tag+'.npz')
    sensor = root / 'sensor910' / (tag+'.npz') if is_u else raw
    p = load(sensor, 'plans')['plans'][:,2]
    seen = np.abs(p-p[:,:1]) > 1e-7
    if is_u:
        src = load(raw, 'w','dense')
        # Invalid offsets are padded with the closest valid endpoint by p1u_clock.
        full = np.concatenate((delta(metrics(src['w'])),delta(src['dense'][...,:5])),1)
        changes = np.concatenate((full[...,:1].min(1),full[...,1:].max(1)),-1)
        key, group, modes = 'main', 'score', ['phase','gru','point']
    else:
        changes = delta(metrics(load(raw,'truth')['truth'][:,2,...,3:6]))
        key, group = '8_learn10','scores'
        modes = ['joint' if batch=='t' else 'abc','gru']
    gains = changes[...,0]
    allowed = (changes[...,1:]<=1e-7).all(-1)
    good = (gains>.01)&allowed
    n = len(p)
    i = np.arange(n)
    row = dict(parents=n//2, histories=n, any_plan=int(good.any(1).sum()),
               first_changes=int((good&seen[...,0]).any(1).sum()),
               original_four=int(good[:,:4].any(1).sum()),
               clairvoyant_mrad=float(np.where(good,gains,0.).max(1).mean()),
               changed_first_clairvoyant_mrad=float(np.where(good&seen[...,0],gains,0.).max(1).mean()))
    choices,real = [],[]
    for mode in modes:
        k = 'main_choice' if is_u else 'choice_8_learn10'
        fn = root/group/(mode+'_'+tag+'.npz')
        signed = get(root/group/(mode+'.json'))
        if is_u:
            assert sha(fn)==signed['rows'][tag]['sha']
        else:
            assert sha(fn)==signed['roots'][tag]['sha']
        z = load(fn,k,key+'_gain')
        a = z[k].astype(int)
        value = gains[i,a]
        np.testing.assert_allclose(pair(value.mean(0)),z[key+'_gain'],atol=1e-6)
        move = a!=0
        change = seen[i,a]
        assert change[move].any(-1).all()
        choices.append(a)
        real.append(value)
        row[mode] = dict(n=int(move.sum()), first=int(change[...,0].sum()),
                         first_diff=np.bincount(change[move].argmax(-1)+1,minlength=11)[1:].tolist(),
                         negative=int((value< -1e-7).sum()),
                         breach=int((~allowed[i,a]).sum()),
                         gain_mrad=float(value.mean()))
    a,b = choices[:2]
    x,y = real[:2]
    row['different_first_between_models'] = int((abs(p[i,a,0]-p[i,b,0])>1e-7).sum())
    row['gap_by_seed'] = (x-y).mean(1).tolist()
    if batch=='t':
        # Match each risk tensor to the signed archive BEFORE using post-hoc labels.
        miss = (a==0)&(b!=0)
        only = (a!=0)&(b==0)
        both = (a!=0)&(b!=0)&(a!=b)
        row['contribution'] = {name:[int(mask.sum()),float(((x-y)*mask).sum())]
                               for name,mask in [('T_only',only),('GRU_only',miss),('different',both)]}
        agree = rejects = bad = 0
        missed = []
        for j in range(3):
            folder = root/'forecasts'/('joint_28_'+str(5011+j))
            f = folder/(tag+'.npz')
            assert sha(f)==get(folder/'receipt.json')['hashes'][tag]
            r = load(f,'r')['r'][:,2].astype('d')
            term = np.logaddexp(0.,-r[...,10])-np.logaddexp(0.,-r[...,11])
            score = term+.5*np.log(.1+np.logaddexp(0.,r[...,0]-.5*r[...,5]))
            score -= .5*np.maximum(0.,(r[...,1:5]+r[...,6:10]).max(-1))
            score[~seen.any(-1)] = -np.inf
            top = score.argmax(1)
            take = a[j]!=0
            assert (top[take]==a[j,take]).all()
            assert score.max(1)[take].min()>=score.max(1)[~take].max()-1e-6
            agree += int(((top==b[j])&miss[j]).sum())
            neg = take & (r[i,a[j],0]<=0)
            rejects += int(neg.sum())
            bad += int((neg&(x[j]<0)).sum())
            missed.extend((r[i,b[j],0]*8)[miss[j]].tolist())
            if tag=='far' and j==1:
                row['far_5012_second_arm']=[
                    dict(parent=t,joint_plan=int(a[j,2*t+1]),gru_plan=int(b[j,2*t+1]),
                         plan4_estimated=float(r[2*t+1,4,0]*8),plan4_actual=float(gains[2*t+1,4]),
                         burden=changes[2*t+1,4,1:].tolist(),score=float(score[2*t+1,4]))
                    for t in (817,670)]
        row['missed']=[agree,float(sum(missed)),float(y[miss].sum())]
        row['chosen_nonpositive_prediction']=[rejects,bad]
    if is_u and tag=='unseen':
        src = load(sensor)
        for z in src.values():
            np.testing.assert_array_equal(z[::2],z[1::2])
        np.testing.assert_array_equal(a[:,::2],a[:,1::2])
        failed = (~allowed[i,a]).reshape(len(a),n//2,2).any((0,2))
        common = (good[::2]&good[1::2]).any(-1)
        both = good.any(1).reshape(-1,2).all(1)
        shared = allowed[::2]&allowed[1::2]
        full = np.where(allowed,gains,0.).max(-1).mean()
        fixed = np.where(shared,pair(gains),0.).max(-1).mean()
        row['twins'] = dict(shared_feasible_positive=int(common.sum()),failed_parents=int(failed.sum()),
            failed_but_common=int((common&failed).sum()),failed_conflict=int((~common&both&failed).sum()),
            failed_missing=int((~both&failed).sum()),individual_oracle=float(full),
            common_oracle=float(fixed),oracle_gap=float(full-fixed))
    return row


def main():
    result = {}
    for batch in 'stu':
        labels = ORIGINAL if batch!='u' else ['check',*ORIGINAL,*EXTRA]
        result[batch] = {tag:history(batch, tag) for tag in labels}
    for stage,mode in zip('stu',['abc','joint','phase']):
        rows = list(result[stage].values())
        result[stage]['sum_counts'] = {k:sum(row[mode][k] for row in rows)
                                       for k in ('n','first','negative','breach')}
    table = [result['t'][k] for k in ORIGINAL]
    scale = sum(v['histories']*3 for v in table)
    result['t']['decomposition'] = {k:dict(count=sum(r['contribution'][k][0] for r in table),
                       mrad=sum(r['contribution'][k][1] for r in table)/scale) for k in table[0]['contribution']}
    result['t']['missed'] = np.sum([v['missed'] for v in table],0).tolist()
    result['t']['nonpositive'] = np.sum([v['chosen_nonpositive_prediction'] for v in table],0).tolist()
    result['t']['records'] = scale
    write(D/'results'/'retrospect.json',result)
    print(result['t']['decomposition'],result['u']['unseen']['twins'])


if __name__=='__main__':
    main()
