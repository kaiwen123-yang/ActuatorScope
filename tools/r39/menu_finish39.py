"""Finish one M5 run after all checks. Produce a report in the controlled output folder only."""
from base39 import *
import timeline39 as timeline
import audit_queue39 as audit
from datetime import datetime

GRAPHS=("motionroots","motionpred","motionteach","motionlearn","motionfirst","motionreceive",
        "motionsecond","motionfinal","motionscore")
R=OUT/"feedback/report"


def report():
    rows=timeline.timeline(OUT,"graph",GRAPHS)
    assert len(rows)==len(GRAPHS)
    assert all(q["status"]=="complete"for q in rows)
    checked=audit.snapshot(OUT,list(GRAPHS),False)
    assert checked["status"]=="signed"and not checked["errors"]
    data=read(R/"motion_results.json")
    assert data["comparisons"]==300
    f=read(OUT/"state/motionscore_summary.json")
    for k,signature in f["files"].items():
        assert sha(OUT/k)==signature
    paired=table(R/"motion_pairs.csv")
    assert len(paired)==300
    def lookup(case,name,measure):
        return next(t for t in paired if t["condition"]==case and t["against"]==name and t["measure"]==measure)
    assert set(data["tests"])=={"original","direct"}
    for key,tests in data["tests"].items():
        for m in ("Q","D","H"):
            z=lookup("early",key,m)
            assert tests[m]==(float(z["lower"])>0. if m=="Q"else float(z["upper"])<=0.)
    assert data["tests"]["direct"]["changed"]==(data["changed"]>819.2)
    assert data["tests"]["direct"]["information"]==(float(lookup("early","DID_direct","Q")["lower"])>0.)
    latest=max(a["finished_BJT"]for a in rows)
    now=datetime.now(timeline.BJ).strftime(timeline.FMT)
    lines=["# M5 同预算闭环检查完成记录","",
       f"末项计算结束于北京时间 {latest}。汇总程序于 {now} 读取签收。运行时长以队列退出记录为准。",
       "",f"主动与直接首选不同 {data['changed']}/8,192。两类命题分别按原始判据核对。",""]
    for k,caption in (("original","同预算候选库"),("direct","同库主动辨识")):
        result=data["tests"][k]
        lines.append(f"- {caption}达到 {sum(result.values())}/{len(result)} 项。"
            +("全部达到。" if all(result.values())else "未达到的项目为 "+"、".join(name for name,v in result.items()if not v)+"。"))
    lines+=["","|条件|主动减去的对照|指标|差值|同时下界|同时上界|","|---|---|---|---:|---:|---:|"]
    for c in ("early","late","none","shift"):
        for other in ("original","direct","DID_direct","static","nodiff","blind","old_active","old_direct"):
            for m in ("Q","D","H"):
                q=lookup(c,other,m)
                lines.append("|"+c+"|"+other+"|"+m+"|"+"|".join(f"{float(q[k]):.7f}"for k in ("difference","lower","upper"))+"|")
    lines+=["","Q 为毫弧度，D 和 H 为比例差，乘 100 得百分点。DID_direct 为主动和直接各自的读包减屏蔽再相减。所有数值均为开发仿真。",
            "","|计算图|任务|实际结束时间，北京时间|","|---|---:|---|"]
    for x in rows:
        lines.append(f"|{x['name']}|{x['success']}/{x['expected']}|{x['finished_BJT']}|")
    lines+=["","各图已按自己的 --check 检查完整输出。此报告另核对跨图收据、评分文件摘要和两类判据。没有上传权重、原始数据或自动推送其他内容。"]
    export(R/"motion_finished.csv",rows)
    f0=R/"motion_finished.md"
    tmp=f0.with_suffix(".part")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(f0)
    write(R/"motion_closed.json",dict(final_job_BJT=latest,summary_BJT=now,graphs=len(rows),
           jobs=checked["jobs"],registered=checked["files"],bytes=checked["bytes"],
           tests=data["tests"],control=sha(R/"motion_results.json"),report=sha(f0),timing=sha(R/"motion_finished.csv")))
    print(latest,now,len(rows),data["tests"],flush=True)


if __name__=="__main__":
    if "--status"in sys.argv:
        for row in timeline.timeline(OUT,"graph",GRAPHS):
            print(row["name"],row["status"],row["success"],row["expected"],row["finished_BJT"],row["estimate_BJT"])
    else:
        report()
