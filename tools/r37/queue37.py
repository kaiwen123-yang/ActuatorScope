"""Finite, receipt-driven D57 experiment graph. Run under tmux, no wall-time stop."""
import fcntl
import json
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

from base37 import D, SRC, TOP, get, sha, write

STATE = D/'state'
PLAN = TOP/'experiments'/'r37'


def usage():
    data = Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines()
    return int(dict(line.split() for line in data)['usage_usec'])/1e6


def spare():
    root = Path('/sys/fs/cgroup')
    stats = dict(line.split() for line in (root/'memory.stat').read_text().splitlines())
    ram = (int((root/'memory.max').read_text())-int(stats['anon'])-int(stats['shmem']))//2**20
    gpu = sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    return int(gpu.splitlines()[0]),ram,shutil.disk_usage(D).free//2**20


def receipt(name):
    return STATE/(name+'.json')


def plan(wave):
    jobs = get(PLAN/(wave+'.json'))
    for name,j in jobs.items():
        assert all(c.isalnum() or c in '_-' for c in name)
        assert len(j['args']) and j['args'][0].endswith('.py')
        assert j['out'] and all(not p.startswith('/') and '..' not in p for p in j['out'])
        assert 0 < j['cpu'] <= 25
        assert name not in j.get('after',[])
    remaining = set(jobs)
    while remaining:
        ready = [k for k in remaining if not remaining.intersection(jobs[k].get('after',[]))]
        if not ready:
            raise ValueError('cycle in '+wave)
        remaining.difference_update(ready)
    return jobs


def report(wave):
    jobs = plan(wave)
    totals = {}
    for name in jobs:
        mark = receipt(name)
        status = get(mark)['status'] if mark.is_file() else 'waiting'
        totals[status] = totals.get(status,0)+1
        if status in ('running','error','blocked'):
            print(name,status,get(mark).get('log',''))
    print(wave,len(jobs),totals)


def ready_output(job):
    return {k:sha(D/k) for k in job['out'] if (D/k).is_file()}


def run(wave):
    lock = (STATE/(wave+'.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs = plan(wave)
    pending = {}
    active = {}
    for name,j in jobs.items():
        f = receipt(name)
        if f.is_file():
            old = get(f)
            if old['status']=='ok':
                if old['job']!=j or old['outputs']!=ready_output(j):
                    raise ValueError('changed completed job '+name)
                continue
            if old['status']=='running' and Path('/proc',str(old['pid'])).exists():
                raise RuntimeError('check already running job '+name)
        pending[name] = j
    stamp,cycles = time.monotonic(),usage()
    measured = 0.
    slots = int(os.getenv('R37_SLOTS','6'))
    assert slots in range(1,7)
    dependencies = {k:w.stem for w in PLAN.glob('wave*.json') for k in get(w)}
    def still_running(node):
        wave = dependencies.get(node)
        if not wave:
            return False
        with (STATE/(wave+'.lock')).open('a') as fp:
            try:
                fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False
    while active or pending:
        for name,(p,rec,log) in list(active.items()):
            rc = p.poll()
            if rc is None:
                continue
            log.close()
            files = ready_output(rec['job']) if rc==0 else {}
            done = rc==0 and set(files)==set(rec['job']['out'])
            rec.update(rc=rc,outputs=files,status='ok' if done else 'error',end=time.time())
            write(receipt(name),rec)
            print(time.strftime('%F %T'),name,rec['status'],rc,flush=True)
            del active[name]
        launched = False
        if pending and len(active)<slots:
            for name,j in list(pending.items()):
                dep = j.get('after',[])
                if any(v in pending or v in active for v in dep):
                    continue
                if any(v not in jobs and (not receipt(v).is_file() or
                           get(receipt(v))['status']=='running') and still_running(v) for v in dep):
                    continue
                if any(not receipt(v).exists() or get(receipt(v))['status']!='ok' for v in dep):
                    write(receipt(name),dict(job=j,status='blocked',after=dep))
                    print('BLOCKED',name,dep,flush=True)
                    del pending[name]
                    continue
                gpu,ram,disk = spare()
                memory = j.get('gpu',0)
                cores = j['cpu']
                busy = sum(r['job']['cpu'] for _,r,_ in active.values())
                total = int(os.getenv('R37_CPU','22'))
                if busy+cores>total or (measured>23.7 and active):
                    continue
                if memory and gpu<memory+8192:
                    continue
                if ram<j.get('ram',4096)+8192 or disk<j.get('disk',256)+16384:
                    continue
                f = receipt(name)
                attempt = get(f).get('attempt',0)+1 if f.is_file() else 1
                if f.is_file():
                    old = get(f)
                    write(STATE/(name+f'.prior{attempt-1}.json'),old)
                tag = f'{name}.{attempt}.log'
                log = (D/'logs'/tag).open('xb')
                command = [sys.executable,'-Bu',str(SRC/j['args'][0]),*j['args'][1:]]
                env = dict(os.environ,OMP_NUM_THREADS=str(cores),MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1',CODEX_HOOK='0')
                if not memory:
                    env['CUDA_VISIBLE_DEVICES']=''
                p = sp.Popen(command,cwd=TOP,env=env,stdout=log,stderr=sp.STDOUT)
                rec = dict(job=j,attempt=attempt,pid=p.pid,log=tag,start=time.time(),status='running',
                           head=(D.parent/'base').read_text().strip() if (D.parent/'base').exists() else 'clean',
                           source=sha(SRC/j['args'][0]),wave=wave)
                write(f,rec)
                active[name] = p,rec,log
                print(time.strftime('%F %T'),name,p.pid,'free MiB',gpu,ram,disk,flush=True)
                del pending[name]
                launched = True
                if memory:
                    break
                if len(active)>=slots:
                    break
        if active or pending:
            time.sleep(4 if launched else 3)
            now,used = time.monotonic(),usage()
            measured=(used-cycles)/(now-stamp)
            stamp,cycles=now,used
    report(wave)
    if any(get(receipt(k))['status']!='ok' for k in jobs):
        sys.exit(1)


if __name__=='__main__':
    if sys.argv[1]=='status':
        for w in sys.argv[2:] or [f.stem for f in sorted(PLAN.glob('wave*.json'))]:
            report(w)
    elif sys.argv[1]=='run':
        run(sys.argv[2])
    else:
        raise ValueError('use status or run WAVE')
