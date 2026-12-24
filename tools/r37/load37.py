"""A fixed sample count for simultaneous utilization, not a training time limit.
No process identifiers, paths, usernames, or device identifiers in the output.
"""
import os
from pathlib import Path
from datetime import datetime,timedelta,timezone
import subprocess as sp
import time
import shutil
import sys
import numpy as np
from base37 import D,TOP,get,write,sha

CG=Path('/sys/fs/cgroup')


def records(p):
    return {k:int(v) for line in (CG/p).read_text().splitlines() for k,v in [line.split()]}


def process_times(active):
    now={}
    for pid in active:
        try:
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            now[pid]=(int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
        except (FileNotFoundError,ProcessLookupError):
            continue
    return now


def take(jobs):
    processes={}
    for k in jobs:
        p=D/'state'/f'{k}.json'
        if p.exists():
            rec=get(p)
            if rec['status']=='running':
                processes[rec['pid']]=rec['wave']
    gpu=lambda key:sp.check_output(['nvidia-smi','--query-'+key,'--format=csv,noheader,nounits'],text=True)
    total,used,busy=map(int,gpu('gpu=memory.total,memory.used,utilization.gpu').strip().split(','))
    apps=[tuple(map(int,v.split(',')))for v in gpu('compute-apps=pid,used_memory').splitlines()]
    memory=records('memory.stat')
    hit=[v for k,v in apps if k in processes]
    return dict(total_mib=total,used_mib=used,gpu_percent=busy,
        worker_gpu_mib=sum(hit),gpu_workers=len(hit),workers=len(processes),
        training=sum(k in ('wave6','wave23','wave48','wave61') for k in processes.values()),
        anon_gib=(memory['anon']+memory['shmem'])/2**30,
        free_gib=shutil.disk_usage(D).free/2**30,stat=records('cpu.stat'),
        cpu=process_times(processes),time=time.monotonic())


def capture(label,count=30):
    assert label.isalnum()
    def at():
        return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    begin=at()
    quota,period=map(int,(CG/'cpu.max').read_text().split())
    jobs=[k for f in (TOP/'experiments/r37').glob('wave*.json')for k in get(f)]
    events=records('memory.events')
    a=take(jobs)
    rows=[]
    for _ in range(count):
        time.sleep(1.)
        b=take(jobs)
        dt=b['time']-a['time']
        cgroup=(b['stat']['usage_usec']-a['stat']['usage_usec'])/(dt*1e6)
        cpu=sum(b['cpu'][k]-a['cpu'][k]for k in set(b['cpu'])&set(a['cpu']))/dt
        rows.append(dict(**{k:v for k,v in b.items()if k not in ('time','cpu','stat')},
             group_cores=cgroup,matched_cores=cpu,interval=dt))
        a=b
    summary={k:dict(mean=float(np.mean(x)),min=min(x),max=max(x))
             for k in rows[0]for x in [[u[k]for u in rows]]}
    result=dict(begin=begin,end=at(),quota=quota/period,limit_gib=int((CG/'memory.max').read_text())/2**30,
         sample_intervals=count,mean_and_range=summary,source=sha(__file__),
         event_delta={k:v-events[k] for k,v in records('memory.events').items()})
    write(D/'audit'/('load_'+label+'.json'),result)
    print(result,flush=True)


if __name__=='__main__':
    capture(sys.argv[1])
