"""Complete D57 queue for an isolated RUN. Status is read-only with respect to training."""
import argparse,os,sys,fcntl,subprocess as sp,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import common as co
D=co.RUN/'p1jo'
HERE=Path(__file__).resolve().parent
def launch(event,*names,cpu=1):
    log=D/'logs'/(event+'.log')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(cpu))
    with log.open('a')as fp:
        job=sp.run([sys.executable,'-Bu',str(HERE/(names[0]+'.py')),*names[1:]],stdout=fp,stderr=fp,env=env)
    co.write(D/'state'/(event+'.queue.json'),dict(args=names,rc=job.returncode,ended=time.strftime('%F %T')))
    print(time.strftime('%F %T'),event,job.returncode,flush=True)
    if job.returncode:raise RuntimeError(f'See p1jo/logs/{event}.log')
def fit(kind):
    launch('queue_fit_'+kind,'p1o_physics',kind)
    launch('queue_blocks_'+kind,'p1k_bank',kind)
def existing():
    # Refuse competing orchestrators in the same RUN, leave other projects untouched.
    guards=[]
    for key in ('teacher','train','pack','stream','score','physics_base','physics_bend',
                 'trainphysics_base','trainphysics_bend','pair'):
        f=D/'state'/(key+'.lock')
        if f.exists():
            fp=f.open('a');fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);guards.append(fp)
    for fp in guards:fp.close()
def status():
    print('Beijing',time.strftime('%F %T'))
    for k in ('teachers','physics_base','physics_bend','trainphysics_base','trainphysics_bend',
              'pack','stage0','stage1','stage2','stage3','stage4','trained','scored','audit'):
        print(k,'receipt' if (D/'state'/(k+'.json')).exists()else 'pending',end=' | ')
    models=list((D/'models').glob('*.json'))
    print('\nWeight records',len(models),'/60. Last steps',sum(json.loads(f.read_text())['step']for f in models))
    print('N',[(k,(D/'reports'/(k+'.json')).exists())for k in ('stream','interaction')])
    print('Aggregates',[(k,(D/'reports'/k).exists())for k in ('clock.json','tables.md','p1o_scale.svg')])
    print('Nonzero worker returns',[(r.stem,x['rc'])for r in (D/'state').glob('*.json')
           if (x:=json.loads(r.read_text())).get('rc',0)!=0])
    print('Nonzero launcher returns',[(r.stem,r.read_text().strip())for r in (D/'state').glob('*.rc')
                                            if r.read_text().strip()!='0'])
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('all','status','verify','diagnose'))
    args=parser.parse_args()
    co.verify()
    if args.action=='status':return status()
    for folder in ('state','logs','reports'):(D/folder).mkdir(exist_ok=True,parents=True)
    with (D/'state'/'master.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='verify':return launch('queue_verify','p1o_verify')
        if args.action=='diagnose':return launch('queue_projection','p1j')
        existing()
        launch('queue_m','p1m',cpu=int(os.environ.get('JO_CPU','22')))
        with ThreadPoolExecutor(2)as pool:list(pool.map(fit,['base','bend']))
        launch('queue_data','p1k_data')
        # The train entry verifies the pilot signature. Do not regenerate a signed check mid-run.
        if not (D/'reports'/'checks.json').exists():launch('queue_smoke','p1k_train','smoke')
        launch('queue_train','p1k_run')
        launch('queue_stream','p1n')
        launch('queue_pair','p1n_pair')
        launch('queue_score','p1o_score')
        with ThreadPoolExecutor(2)as pool:
            clock=pool.submit(launch,'queue_clock','p1o_clock',cpu=int(os.environ.get('JO_CPU','18')))
            launch('queue_verify','p1o_verify')
            launch('queue_plot','p1o_plot')
            clock.result()
        launch('queue_support','p1o_support')
        launch('queue_geometry','p1o_geometry')
        launch('queue_tables','p1o_tables')
if __name__=='__main__':main()
