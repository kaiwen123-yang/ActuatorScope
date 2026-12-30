"""Regenerate the two NR figures from published aggregate files only."""
from dx_registry import REPORT,table,require
from jx_figure import Chart,GREEN,BLUE,RUST,INK,GREY,MUTED
import sys
def single(tab,**keys):
    q=[a for a in table(REPORT/f"nr_{tab}.csv")if all(a[k]==str(v)for k,v in keys.items())]
    require(len(q)==1,(tab,keys))
    return q[0]
def risk():
    c=Chart("逐轴风险判断，漏报和误报有多大变化？","同一候选、同一阈值 0.32  ·  各系统等权，越低越好  ·  两个面板尺度相同")
    for x,name,key in ((36,"实际增加时漏报","parent_miss"),(550,"没有增加时误报","parent_alarm")):
        c.panel(x,name,"每组 72 个系统  ·  0% 至 65%")
        for j,(root,label)in enumerate(((4050013,"开发检验"),(4050021,"第一批控制"),(4050022,"第二批控制"))):
            v=[float(single("trade_comparison",root=root,group="all",method=k,rule="four")[key])for k in ("lh","parts")]
            y=248+100*j
            c.text(x+24,y,label,18,INK,600)
            c.text(x+465,y,f"{100*(v[1]-v[0]):+.2f} 个百分点",16,GREEN if v[1]<v[0]else RUST,600,"end")
            for h,(txt,color)in enumerate((("LH",GREY),("NR",GREEN))):
                w=325*v[h]/.65;require(0<=w<=325,root)
                c.text(x+24,y+26+h*25,txt,15,color,600)
                c.rect(x+65,y+13+h*25,w,14,color,3)
                c.text(x+465,y+26+h*25,f"{v[h]*100:.2f}%",16,color,600,"end")
    return c.finish("两批控制检验中，两种错误率的点估计都降低。配对区间仍包含零。",
       "开发折按系统等权与按通道累计的漏报趋势相反。这里展示的是系统等权结果。")
def flow():
    c=Chart("每 72 个系统，哪些能反复找到并选中合格动作？","三种子 × 两份未来 × 两档积分密度  ·  参照为同一 B 只反馈，保持原 24 项逐轴判据")
    for x,root in ((36,4050021),(550,4050022)):
        c.panel(x,"系统组 "+str(root),"每一步都沿用上一行筛出的系统  ·  分母 72")
        r=single("ceiling_constraints",root=root,method="primary",criterion="joint")
        stages=(("全部独立系统",72,GREY),("至少一个条件有解",int(r["one_at_least"]),BLUE),
          ("每种条件都有解",int(r["each_has_one"]),BLUE),("每个种子都能跨未来用同一动作",int(r["repeat_eligible"]),BLUE),
          ("主策略反复选中",int(r["selected"]),GREEN))
        for j,(label,n,color)in enumerate(stages):
            c.row(x,246+j*62,label,n,72,color,f"{n} / 72")
    return c.finish("每组都有 48 个系统在全部条件中从未出现完整合格动作。",
      "能找到但没选中的分别为 5、3 个系统。统计只涵盖已生成的九个方向，未证明其他方向不可行。")
if __name__=="__main__":
    for k,text in (("risk",risk()),("coverage",flow())):
        path=REPORT/f"nr_{k}.svg"
        if sys.argv[1:]==["--write"]:
            require(not path.exists(),path.name);path.write_bytes(text.encode())
        require(path.read_bytes()==text.encode(),path.name)
        print(path.name,len(text))
