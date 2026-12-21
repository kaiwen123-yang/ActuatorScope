"""Finite autonomous AS-R36B follow-up. Default is local scoring. No device API."""
from common import *
import concurrent.futures as cf
import fcntl, subprocess, sys, argparse
from datetime import datetime
from zoneinfo import ZoneInfo
from itertools import product

ORDER=[1,8,2,4]
STATE=RUN/"state"
def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

def status(phase,**kwargs):
    write(STATE/"campaign.json",dict(time=now(),phase=phase,**kwargs))
    print(now(),phase,kwargs,flush=True)

def gpu_room():
    while True:
        value=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free",
            "--format=csv,noheader,nounits"],text=True).splitlines()[0])
        if value>=26000:return
        time.sleep(25)

def execute(name,cmd):
    log=RUN/"logs"/(name+".log")
    for trial in (1,2):
        with log.open("a") as out:
            print(now(),"attempt",trial,file=out,flush=True)
            rc=subprocess.call([sys.executable,"-Bu","tools/r36/longrun.py",*map(str,cmd)],cwd=TOP,stdout=out,stderr=subprocess.STDOUT)
        write(STATE/(name+".json"),dict(time=now(),attempt=trial,rc=rc,digest=sha(log)))
        if not rc:return True
    return False

def job(group):
    variant,s,n=group;ok=True
    for lane in ("clean","withK"):
        gpu_room()
        name=f"multi-{n}-{variant}-{s}-{lane}"
        if not execute(name,(variant,s,lane,n)):ok=False
    return ok

def commit(n,sync):
    key="long"+str(n);ev="AS-R36M"+str(n)
    src=OUT/(key+".json");r=json.loads(src.read_text())
    check(r["models"]==24 and r["records_per_family"]==n and r["valid_files"]==12,"count")
    check(not r["hardware"] and not r["sealed"] and r["design"]==CFG["version"],"scope")
    check(set(r)==set("scope design hardware sealed records_per_family models valid_files steps train_cuts means paired columns".split()),"schema")
    def check_numeric(z):
        if isinstance(z,dict):
            for v in z.values():check_numeric(v)
        else: check(np.isfinite(np.asarray(z,dtype=float)).all(),"invalid export")
    check_numeric(r["means"]);check_numeric(r["paired"])
    d=r["paired"]["signed_T5"]["gain"][-1]
    c=r["paired"]["signed_Ktime"]["gain"][-1]
    cols=["plain_T5","plain_T5-X","plain_T6","plain_Ktime","signed_T5","signed_T5-X","signed_T6","signed_Ktime"]
    check(sorted(r["means"])==sorted(cols),"arms")
    row=f"{n*12} 条标定，16 步有符号版 T5 减 T6 角度 MAE {d[0]:+.6f} mrad、电流 MAE {d[1]*1000:+.4f} mA、峰值 MAE {d[2]*1000:+.4f} mA。错配减 T6 峰值 MAE {c[2]*1000:+.4f} mA。正号有利于 T6。"
    print(row,flush=True)
    if not sync:return
    receipt=STATE/(ev+".published")
    if receipt.exists():return
    stamp=STATE/(ev+".date")
    if not stamp.exists():stamp.write_text(now()[:10])
    day=stamp.read_text().strip()
    check(day==datetime.fromisoformat(day).date().isoformat(),"date")
    folder=Path("experiments/r36");dest=folder/src.name
    daily=Path("logs/daily")/(day+".md");overview=folder/"README.md"
    prev=(RUN/"base").read_text().strip()
    check(len(prev)==40 and all(v in "abcdef0123456789" for v in prev),"prev")
    if not daily.exists():
        # A sparse checkout may have an existing tracked log on another day.
        tracked=subprocess.run(["git","show",(RUN/"tree").read_text().strip()+":"+str(daily)],capture_output=True)
        if tracked.returncode==0:daily.write_bytes(tracked.stdout)
        else:daily.write_text("# ActuatorScope 研究日志 "+day+"\n")
    if dest.exists():check(sha(dest)==sha(src),"different existing report")
    else:dest.write_bytes(src.read_bytes())
    if "## "+ev+"　" not in daily.read_text():
        with daily.open("a") as f:
            f.write(f"\n## {ev}　四步训练与连续回放\n\n- 上一阶段核验提交 {prev[:12]}。开发比较检验真实 K 与时序错配，冻结源主干。运行 python -B tools/r36/longrun.py score {n}，24 个模型、12 条已见验证轨迹，按种子及文件配对。[协议](../../experiments/r36/queue.md) · [数值](../../{dest})。\n- {row} 仅为已录目标条件回放，尚缺独立载荷与真实控制确认。继续执行清单内未完成的开发项，不转入实物。\n")
    if "## "+ev+" " not in overview.read_text():
        with overview.open("a") as f:f.write(f"\n## {ev} · [四步训练，标定 {12*n} 条]({src.name})\n\n{row}\n")
    # The local publisher must be installed manually in the private D57 run and enabled explicitly.
    cmd=[sys.executable,"-Bu",str(RUN/"tools/publish.py"),ev+" 汇总四步训练与"+str(n*12)+"条标定的来源对照",str(dest),str(overview),str(daily)]
    for delay in (0,5,15):
        time.sleep(delay)
        if not subprocess.call(cmd,cwd=TOP) and receipt.exists():return
    raise RuntimeError("publish pending "+ev)

def main(sync):
    verify()
    check(__debug__,"assertions must be enabled")
    if sync:
        check(os.environ.get("AS_SYNC")=="r36-authorized" and (RUN/"tools/publish.py").is_file(),"publisher disabled")
    with (STATE/"campaign.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=[];failed=[]
        for n in ORDER:
            verify()
            if sync and (STATE/f"AS-R36M{n}.published").exists():continue
            status("training",records_per_family=n)
            jobs=list(product(("plain","signed"),SEEDS,[n]))
            with cf.ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(job,jobs))
            if not all(results) or not execute("long-score-"+str(n),("score",n)):
                failed.append(n);status("failed-lane",failed=failed);continue
            status("scored",records_per_family=n,export=sha(OUT/f"long{n}.json"))
            if pending:pending.append(n);continue
            try:commit(n,sync)
            except Exception:
                import traceback
                traceback.print_exc();pending.append(n)
        status("attention" if pending or failed else "complete",unpublished=pending,failures=failed)
        if pending or failed:raise SystemExit(1)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--sync",action="store_true",help="only for a preconfigured signed-off publishing environment")
    main(cli.parse_args().sync)
