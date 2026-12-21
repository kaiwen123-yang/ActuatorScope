"""Assemble a numeric-only four-budget report. Wait for all stage receipts before optional publication."""
from common import *
import sys,subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

def summarize(n):
    p=OUT/f"long{n}.json"; a=json.loads(p.read_text())
    check(a["models"]==24 and a["valid_files"]==12 and a["records_per_family"]==n,"fold counts")
    check(a["steps"]==[1,4,8,16] and not a["hardware"] and not a["sealed"],"scope")
    result={}
    for key in ["signed_T5","plain_T5","signed_Ktime","plain_Ktime","interaction"]:
        d=a["paired"][key]
        v=np.array([d[k][3] for k in ("gain","lo","hi")])*[1,1e3,1e3,1e3]
        check(v.shape==(3,4) and np.isfinite(v).all(),"metrics")
        if key!="interaction":
            ref=key.split("_")[-1];kind=key.split("_")[0]
            means=np.array(a["means"][key][3])-np.array(a["means"][kind+"_T6"][3])
            np.testing.assert_allclose(means*np.array([1.,1000,1000,1000]),v[0],atol=1e-7)
        result[key]=v
    return result

def document(budgets):
    table=["# AS-R36Z　四档标定的四步训练和 16 步回放","",
       "[协议](queue.md) · [第一轮一步训练](stage4.md) · [迁移验证边界](../../docs/58_AK60-6到PiPER-H迁移验证.md)","",
       "所有表中的差均为对照减 T6，正值有利于 T6。12 条已见空载验证轨迹、367 个非重叠窗口、三种子。每档 24 个目标头。按文件配对重抽的 95% 描述区间不代表独立日期或多台机器。当前指令条件回放未验证未执行控制律或实际负担。","","|目标标定条数|模型|对照|角度差 mrad|电流差 mA|最大绝对电流峰值误差差 mA [区间]|低估差 mA|","|---:|---|---|---:|---:|---:|---:|"]
    values=[]
    for n in budgets:
        r=summarize(n)
        for k in ("plain_T5","signed_T5","plain_Ktime","signed_Ktime"):
            g,lo,hi=r[k];model,ref=k.split("_")
            table.append(f"|[{n*12}](long{n}.json)|{model}|{ref}|{g[0]:+.6f}|{g[1]:+.4f}|{g[2]:+.4f} [{lo[2]:+.4f},{hi[2]:+.4f}]|{g[3]:+.4f}|")
        values.append([r[t][0,2] for t in ("signed_T5","signed_Ktime","interaction")])
    a=np.array(values)
    counts=[int(x) for x in (a>0).sum(0)]
    table+=["","## 归因检查","",
           f"有符号版 T6 的峰值误差在 {counts[0]}/{len(budgets)} 档低于 T5，在 {counts[1]}/{len(budgets)} 档低于错配负对照。结构和来源的增益之差有 {counts[2]}/{len(budgets)} 档为正。各档使用同一批验证记录，不是独立重复。差值和区间要同时看。","",
           "Ktime 保持输入与每条 K 记录的标签边缘分布，将目标平移半段。该负对照会制造不相容样本。T5-X 是同一公开设备的额外负载。当前不能认领跨设备闭环优势。保留普通主干、相同历史的物理观察器、岭回归和独立参考。","",
           "本清单结束后停止，不启动设备、正式测试或外检。后续需独立计量、装载、控制器配对和受限交互评估。"]
    return "\n".join(table)+"\n",counts

def main(sync):
    verify()
    report_body,counts=document([1,2,4,8])
    if not sync:
        print(report_body);return
    check(os.environ.get("AS_SYNC")=="r36-authorized" and __debug__,"publisher disabled")
    state=RUN/"state"
    check(json.loads((state/"campaign.json").read_text())["phase"]=="complete","not complete")
    for n in (1,2,4,8):
        check((state/f"AS-R36M{n}.published").is_file(),"receipt")
        check(sha(OUT/f"long{n}.json")==sha(TOP/f"experiments/r36/long{n}.json"),"published report mismatch")
        check(len(json.loads((RUN/f"models/long/manifest_{n}.json").read_text()))==24,"models")
    if (state/"AS-R36Z.published").exists():return
    today=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    log=Path("logs/daily")/(today+".md")
    check(log.exists(),"check Beijing day journal")
    doc=Path("experiments/r36/multistep.md");idx=doc.with_name("README.md")
    if doc.exists():check(doc.read_text()==report_body,"report drift")
    else:doc.write_text(report_body)
    last=(RUN/"base").read_text().strip()
    check(len(last)==40 and all(x in "0123456789abcdef" for x in last),"previous revision")
    if "## AS-R36Z" not in idx.read_text():
        with idx.open("a") as g:g.write("\n## AS-R36Z · [四档 96 项多步适配汇总](multistep.md)\n")
    if "## AS-R36Z" not in log.read_text():
        with log.open("a") as g:
            g.write(f"\n## AS-R36Z　多步迁移开发清单收尾\n\n- 上一事件 {last[:12]} 及全部预算已核验。python -B tools/r36/finish.py 复核 96 组目标头，12 条空载验证记录的 367 窗。见[逐档表与限制](../../experiments/r36/multistep.md)。有符号版峰值 MAE 均值低于 T5 和 Ktime 的预算数分别为 {counts[0]}/4、{counts[1]}/4。各档共享验证记录，不能当作独立外检。未测新硬件或正式牵引，后续先确认计量和未见工况。\n")
    subprocess.run([sys.executable,"-Bu",str(RUN/"tools/publish.py"),"AS-R36Z 汇总四档多步训练与时间错配对照",str(doc),str(idx),str(log)],check=True)
if __name__=="__main__":main("--sync" in sys.argv)
