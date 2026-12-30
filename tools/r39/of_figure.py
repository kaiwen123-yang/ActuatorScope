"""Regenerate the two public summaries from checked aggregate CSVs only."""
from jx_figure import Chart,INK,GREEN,BLUE,GREY,RUST,MUTED
from dx_registry import REPORT,table,require
import sys
def row(key,**match):
    values=[v for v in table(REPORT/("of_"+key+".csv"))if all(v[k]==str(t)for k,t in match.items())]
    require(len(values)==1,(key,match))
    return values[0]
def selection():
    c=Chart("沿面控制的损失发生在哪一步","每组 72 个独立仿真系统。每个候选都要过三个初始化、两种未来与两种积分密度。")
    for x,seed in ((36,4060031),(550,4060032)):
        c.panel(x,"第"+("一"if x==36 else"二")+"组  ·  "+str(seed),"同一个候选槽跨 12 个条件，条形上限 72")
        for j,(name,key,field,color)in enumerate((
                ("有候选满足力和运动任务","task","one_slot",BLUE),
                ("有候选同时满足逐轴要求","joint","one_slot",BLUE),
                ("多机理选择器实际选中合格动作","joint","drive",GREEN),
                ("有合格候选每次都改善超过 0.01 N","large","one_slot",RUST),
                ("选择器命中这个幅度","large","drive",RUST))):
            v=int(row("summary_coverage",root=seed,menu="eligible",target=key)[field])
            c.row(x,243+j*62,name,v,72,color,str(v)+" / 72")
    return c.finish("第二组第 48 父有合格的大幅动作，选择器给出了另一个 J4 轴矩 RMS 略有增加的动作。",
        "同一动作在一个系统上经多次扰动检验，仍只提供一个独立系统的证据。")
def trade():
    c=Chart("B 在新系统上仍有漏报与误报的取舍","固定训练、校准和动作集合。按事件合计，各组 72 个父系统。越低越好。")
    for x,key,name in ((36,"pooled_miss","漏报率"),(550,"pooled_alarm","误报率")):
        c.panel(x,name,"上升阈值 1e−7，图中条形上限 60%")
        for i,seed in enumerate((4060041,4060042)):
            y=231+i*152
            c.text(x+24,y,str(seed),16,MUTED,700)
            for j,(m,label,col)in enumerate((("lh","LH",GREY),("blend","NR 混合",BLUE),
                    ("drive","多机理 95%",GREEN),("budget","复验 83%",RUST))):
                v=float(row("rep_rates",root=seed,model=m,group="all")[key])
                c.text(x+24,y+26+j*28,label,16,INK)
                c.rect(x+149,y+12+j*28,242,14,"#edf2f6",3)
                c.rect(x+149,y+12+j*28,242*v/.6,14,col,3)
                c.text(x+471,y+26+j*28,f"{v:.2%}",16,col,700,"end")
    return c.finish("83% 预算两组误报均下降。合计漏报在第一组高于 NR，第二组高于 LH。",
        "95% 和 83% 指各通道在校准集上允许的误报数相对 LH 的比例。新系统沿用封存的报警分数阈值。")
if __name__=="__main__":
    for k,v in (("coverage",selection()),("budget",trade())):
        p=REPORT/("of_"+k+".svg")
        if sys.argv[1:]==["--write"]:
            require(not p.exists(),p);p.write_bytes(v.encode())
        else:require(p.read_bytes()==v.encode(),p)
        print(p.name,len(v))
