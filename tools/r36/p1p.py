"""P1P recovery and reproducible offline orchestration in an isolated RUN."""
from pathlib import Path
import sys,os,fcntl,subprocess as sp,time,json
from concurrent.futures import ThreadPoolExecutor
import common as co
D=co.RUN/'p1p'
HERE=Path(__file__).resolve().parent
def execute(name,*args,cpu=1):
    key='_'.join([name,*args])
    with (D/'logs'/('run_'+key+'.log')).open('a')as f:
        rc=sp.run([sys.executable,'-Bu',str(HERE/('p1p_'+name+'.py')),*args],
            env=dict(os.environ,OMP_NUM_THREADS=str(cpu),MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            stdout=f,stderr=f).returncode
    co.write(D/'state'/('run_'+key+'.json'),dict(args=args,name=name,time=time.strftime('%F %T'),rc=rc))
    if rc:raise RuntimeError('inspect run_'+key+'.log')
    print('OK',key,time.strftime('%F %T'),flush=True)
def status():
    print(time.strftime('%F %T'),'Beijing time')
    for r in ('generated','base','bend','packed','online','trained','scored','stream','audit','reported','supplement'):
        print(r, 'signed' if (D/'state'/(r+'.json')).exists()else 'pending',end='   ')
    print()
    rows=[json.loads(f.read_text())for f in (D/'models').glob('*.json')]
    print('Weight records',len(rows),'/28; steps',sum(r['steps']for r in rows),'/159744; scored',len([p for p in (D/'pred').glob('*.json')if not p.stem.startswith('previous')]))
    print('Additional six weights',len(list((D/'moment'/'models').glob('*.json'))),'/6, separate scoring', (D/'moment'/'scored.json').exists())
    for f in sorted((D/'logs').glob('*.log')):
        if not f.stem.endswith(('4711','4712','4713'))or (D/'models'/(f.stem+'.json')).exists() or (D/'moment'/'models'/(f.stem+'.json')).exists():continue
        print(f.stem,(f.read_text().splitlines()or ['pending'])[ -1][:170])
    recovered={}
    if (D/'moment'/'scored.json').is_file() and (D/'state'/'supplement.json').is_file():
        for name in ('p1pmscore','p1pextra'):
            old=D/'state'/(name+'.rc')
            retry=D/'state'/(name+'2.rc')
            if old.is_file()and retry.is_file()and old.read_text().strip()!='0'and retry.read_text().strip()=='0':
                recovered[name]=name+'2'
    print('historical nonzero returns with verified recovery',recovered)
    print('outstanding nonzero returns',[(f.stem,f.read_text().strip())for f in (D/'state').glob('*.rc')
            if f.read_text().strip()!='0'and f.stem not in recovered],
          [f.stem for f in (D/'state').glob('*.json')if json.loads(f.read_text()).get('rc',0)])
def extra():
    assert (D/'state'/'trained.json').exists() and (D/'state'/'scored.json').exists()
    execute('clock','prepare',cpu=17)
    execute('clock','score')
    execute('switch',cpu=16)
    execute('newroots',cpu=12)
    execute('moment_train','pilot')
    execute('moment_train','queue')
    execute('moment_score')
    execute('refresh',cpu=12)
    execute('supplement')
def main(mode):
    co.verify()
    if mode=='status':return status()
    assert mode in ('all','verify','previous','report','supplement','plot','full','check-extra')
    for sub in ('state','logs'):(D/sub).mkdir(exist_ok=True,parents=True)
    with (D/'state'/'master.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='check-extra':return execute('supplement')
        if mode not in ('all','supplement','full'):return execute(mode)
        # Prevent a second launch while separate staged tmux tasks are using this RUN.
        for f in (D/'state').glob('*.lock'):
            if f.stem=='master':continue
            with f.open('a')as test:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='supplement':return extra()
        execute('data',cpu=22)
        with ThreadPoolExecutor(2)as pool:
            list(pool.map(lambda name:execute('fit',name),('base','bend')))
        execute('pack')
        if not (D/'reports'/'pilot.json').exists():execute('train','smoke')
        if not (D/'state'/'online.json').exists():execute('stream','generate',cpu=18)
        execute('queue')
        execute('stream','score')
        execute('score')
        execute('primary')
        execute('verify')
        execute('report')
        execute('plot')
        if mode=='full':extra()
        status()
if __name__=='__main__':main(sys.argv[1]if len(sys.argv)>1 else 'status')
