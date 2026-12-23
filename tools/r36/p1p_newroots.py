"""Fresh roots held away from P1P. Replays the same generator under disjoint seeds."""
from pathlib import Path
import sys,json,fcntl,time
import numpy as np
import torch as t
import p1p_fit as fit
import p1p_data as d
import p1p_pack as pack
import p1n as n
from p1k_data import SCALES,controls
from p1p_data import D,co
E=D/'moment'
for name in ('data','models','resume','reports','pred'):(E/name).mkdir(parents=True,exist_ok=True)
TAGS=('mix1','mix2','far','load1','load2','idle1','idle2','exact')
FRESH={name:(397210+i,2048 if name.startswith('idle')else 1024,d.TAGS[name][-1])for i,name in enumerate(TAGS)}
def file(tag):return E/'data'/(tag+'.npz')
def sign():return [co.sha(__file__),co.sha(n.__file__),*pack.sign()]
def fetch(tag):
    f=file(tag)
    rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['sig']==sign() and rec['sha']==co.sha(f) and rec['seed']==FRESH[tag][0]
    with np.load(f)as a:return {k:a[k]for k in a.files}
@t.inference_mode()
def generate():
    co.verify()
    assert not ({v[0]for v in FRESH.values()}&{v[0]for v in d.TAGS.values()})
    # This process only. Neither fitting nor the networks receive a group/seed identifier.
    bodies={}
    for tag in TAGS:
        if file(tag).with_suffix('.json').exists():fetch(tag);continue
        original=d.TAGS[tag]
        try:
            d.TAGS[tag]=FRESH[tag]
            z,x,u,eps,group,pair,kind=d.simulate(tag)
        finally:d.TAGS[tag]=original
        h,y=d.m.simulate(z,x,u)
        rx=np.rint((h[:,:,:3]+eps)/d.p.UNIT)*d.p.UNIT
        view=dict(commands=x.astype('f'),rx=rx.astype('f'),valid=np.ones_like(rx,dtype='f'))
        bodies[tag]=(view,u.astype('f'),y[...,:6].astype('f'),group,[])
    for kind in ('base','bend'):
        n.select(kind)
        for tag,(vis,u,y,group,fits)in bodies.items():
            parts=[fit.compute({k:v[i:i+512]for k,v in vis.items()},u[i:i+512])for i in range(0,len(u),512)]
            full={k:np.concatenate([p[k]for p in parts])for k in parts[0]}
            fits.append(full)
            print(kind,tag,len(u),flush=True)
            if len(fits)<2:continue
            x,c,p=pack.form(vis,u,*fits)
            b=controls(*[{k:v[k]for k in ('theta','physical','wide','cost')}for v in fits])[0]
            f=file(tag)
            co.save(f,x=x,c=c,plan=p,truth=y,group=group,best=b['best'],soft=b['soft'])
            co.write(f.with_suffix('.json'),dict(sig=sign(),sha=co.sha(f),seed=FRESH[tag][0]))
    co.write(E/'data.json',dict(source=sign(),roots=FRESH,hashes={k:co.sha(file(k))for k in TAGS}))
if __name__=='__main__':
    with (D/'state'/'momentdata.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate()
