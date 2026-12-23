"""D57 reproducible entry. Put all in tmux with a fresh exported RUN, or use status on an existing one."""
import sys,time,json,fcntl,os,subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import common as co
D=co.RUN/'p1r'
HERE=Path(__file__).resolve().parent
def status():
    print(time.strftime('%F %T'),'Beijing')
    for k in ('generated','base','bend','world','packed','trained','scored','probed','audit','reported','value','secondary','weak','decision','cross','consistency'):
        print(k,'signed'if (D/'state'/(k+'.json')).is_file()else 'pending',end='   ')
    print()
    models=[json.loads(f.read_text())for f in (D/'models').glob('*.json')]
    print('Weight records',len(models),'/17, signed updates',sum(x['steps']for x in models),'/34816')
    for p in sorted((D/'logs').glob('*_16_48*.log')):
        if not (D/'models'/(p.stem+'.json')).exists():print(p.stem,(p.read_text().splitlines()or ['starting'])[-1][:110])
    history=[p.stem for p in (D/'state').glob('*.rc')if p.read_text().strip()!='0']
    fixed={'p1rtrain':'p1rrecover','p1rpack':'p1rpack2','p1rscore':'p1rscore3','p1rscore2':'p1rscore3',
        'p1rlive':'p1rlive3','p1rlive2':'p1rlive3','p1raudit':'p1raudit3','p1raudit2':'p1raudit3',
        'p1rreport':'p1rreport3','p1rreport2':'p1rreport3','p1rfirst':'p1rfirst2','p1rsecondary':'p1rsecondary2',
        'p1rplots':'p1rplots2','p1rgtestset':'p1rgtestset2','p1rgscore':'p1rgscore5','p1rgscore2':'p1rgscore5','p1rgscore3':'p1rgscore5',
        'p1rgscore4':'p1rgscore5','p1rgcheck':'p1rgcheck4','p1rgcheck2':'p1rgcheck4','p1rgcheck3':'p1rgcheck4'}
    print('Support records',len(list((D/'support'/'models').glob('*.json'))),'/6; audited', (D/'support'/'state'/'audit.json').is_file())
    recovered={k:v for k,v in fixed.items()if k in history and (D/'state'/(v+'.rc')).is_file()
               and (D/'state'/(v+'.rc')).read_text().strip()=='0'}
    print('Historical returns with passed replacement',recovered)
    print('Unresolved launchers',[k for k in history if k not in recovered])
    print('Nonzero workers',[p.stem for p in (D/'state').glob('*.json')if json.loads(p.read_text()).get('rc',0)])
def run(name,*args,cpu=1):
    tag='job_'+'_'.join([name,*args]);log=D/'logs'/(tag+'.log')
    env=dict(os.environ,OMP_NUM_THREADS=str(cpu),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with log.open('a')as f:
        job=sp.run([sys.executable,'-Bu',str(HERE/('p1r_'+name+'.py')),*args],env=env,stdout=f,stderr=f)
    co.write(D/'state'/(tag+'.json'),dict(job=tag,rc=job.returncode,ended=time.strftime('%F %T')))
    print(tag,job.returncode,flush=True)
    if job.returncode:raise RuntimeError(tag)
def support():
    (D/'support'/'tmp').mkdir(parents=True,exist_ok=True)
    for part in ('train','generate','base','bend','world','test'):run('support',part,cpu=12 if part=='generate'else 1)
    run('change','queue');run('change','score');run('support_verify')
def main(mode):
    co.verify()
    if mode=='status':return status()
    assert mode in ('all','verify','report','full','value_verify','support','support_verify','plot','decision')
    for name in ('state','logs'):(D/name).mkdir(exist_ok=True,parents=True)
    with (D/'state'/'master.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode not in ('all','full','support'):return run(mode)
        for path in (D/'state').glob('*.lock'):
            if path.stem!='master':
                with path.open('a')as check:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='support':return support()
        run('data',cpu=22)
        with ThreadPoolExecutor(2)as pool:
            list(pool.map(lambda k:run('fit',k),('base','bend')))
        run('world');run('filter')
        smoke=[(k,'1')for k in ('joint','gru','fixed','nopair','norest','carry','open')]+[(k,'0')for k in ('joint','gru')]
        def pilot(item):
            k,l=item
            if not (D/'reports'/f'pilot_{k}_{l}.json').exists():run('train','smoke',k,l)
        with ThreadPoolExecutor(4)as pool:list(pool.map(pilot,smoke))
        run('evidence');run('queue');run('score');run('online');run('probe')
        run('first');run('verify');run('report');run('lag');run('attribution');run('consistency')
        if mode=='full':
            run('opportunity',cpu=16);run('value');run('value_verify');run('plot')
            run('fast');run('simd');run('margin');support()
            run('oracle');run('weakdata',cpu=12);run('weak');run('decision');run('cross')
        status()
if __name__=='__main__':main(sys.argv[1]if len(sys.argv)>1 else 'status')
