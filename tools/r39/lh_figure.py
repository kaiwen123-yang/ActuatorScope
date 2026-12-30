"""Produce the actuator-specific sign error and joint eligibility figures from frozen CSV."""
from dx_registry import REPORT,table,require
from jx_figure import Chart,INK,GREEN,RUST,GREY,BLUE,MUTED
import sys
def get(key,**where):
    v=[r for r in table(REPORT/f"lh_{key}.csv")if all(r[k]==val for k,val in where.items())]
    require(len(v)==1,(key,where))
    return v[0]
def motor():
    ch=Chart("改变命令后，各电机的负担增加能被识别吗？","4040013  ·  72 个独立系统，774 条非零候选  ·  三模型平均，统一阈值 0.32")
    ch.rect(36,124,1008,421,"#ffffff",14)
    ch.text(67,166,"关节",19,INK,700)
    cols=("rms_A","rms_Nm","peak_A","peak_Nm")
    for i,t in enumerate(("电流 RMS","轴矩 RMS","电流峰值","轴矩峰值","综合误报率")):
        ch.text(222+175*i,166,t,19,INK,700,"middle")
    for j in range(6):
        h=187+j*58
        ch.text(68,h+31,"J"+str(j+1),20,INK,700)
        negatives=0;false=0
        for i,k in enumerate(cols):
            r=get("risk_axes",method="aware_balanced",group="all",channel=k,axis=str(j+1))
            n=int(r["increase"]);ok=n-int(r["misses"])
            negatives+=int(r["points"])-n;false+=int(r["alarms"])
            value=ok/n
            color=GREEN if value>=.65 else RUST if value<.5 else BLUE
            ch.rect(142+175*i,h,160,48,"#e5f4f0"if value>=.65 else "#f9ebe0"if value<.5 else"#eaf2fb",5)
            ch.text(222+175*i,h+22,f"{value*100:.0f}%",18,color,700,"middle")
            ch.text(222+175*i,h+41,f"{ok} / {n}",14,MUTED,400,"middle")
        ch.text(922,h+30,f"{100*false/negatives:.1f}%",20,RUST,600,"middle")
    return ch.finish("前四列显示实际升高时的检出比例。末列汇总未增加却报警的比例。",
         "每个格子的分母来自同一批系统，不能视为独立电机数。负担增加不等于超过硬件限值。")
def eligible():
    ch=Chart("扩大候选后，有解和选中仍有差距","每行 72 个独立系统  ·  三个种子、两种未来与两种积分密度均须通过  ·  越高越好")
    for x,title,k in ((36,"保住接触任务","task"),(550,"再保全部 24 项逐轴负担","joint")):
        ch.panel(x,title,"实心为联合评分，浅色为事后可行上限")
        data=[]
        for batch,lbl in (("same","原批 4030033"),("fresh","新批 4040021")):
            sel=int(get("judge_strict",cohort=batch,group="all",method="robust")[k])
            top=int(get("multi_ceiling",set=batch,metric=k,menu="expanded")["independent_seeds"])
            data.append((lbl+"  ·  11 槽",sel,top))
        for cohort in ("4040051","4040052"):
            q=get("choice_menu",cohort=cohort,criterion=k,method="robust")
            data.append(("复验 "+cohort+"  ·  4 槽",int(q["actual"]),int(q["feasible"])))
        maximum=50 if k=="task"else 4
        for j,(name,sel,top)in enumerate(data):
            y=252+j*74
            require(0<=sel<=top<=maximum,(sel,top))
            ch.text(x+24,y,name,17,INK)
            ch.text(x+469,y,f"选中 {sel}   可行 {top}",17,GREEN if sel else RUST,600,"end")
            ch.rect(x+24,y+12,445,13,"#edf2f5",3)
            ch.rect(x+24,y+12,445*top/maximum,13,"#adc7db",3)
            ch.rect(x+24,y+12,445*sel/maximum,13,GREEN,3)
        ch.text(x+24,532,"横轴 0 至 "+str(maximum)+" 个系统",15,MUTED)
    return ch.finish("两批四槽复验中，分别有 1 和 3 个系统存在反复合格动作，联合排序都未选中。",
       "不同面板采用不同的横轴尺度。原候选、全时刻对照和单种子软件时钟分开计分。")
if __name__=="__main__":
    for label,v in (("motor",motor()),("eligible",eligible())):
        path=REPORT/f"lh_{label}.svg"
        if sys.argv[1:]==["--write"]:
            require(not path.exists(),path.name);path.write_bytes(v.encode())
        require(path.read_bytes()==v.encode(),path.name)
        print(path.name,len(v))
