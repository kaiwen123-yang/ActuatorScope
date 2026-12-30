"""Read-only, byte-reproducible charts from signed public tables."""
from dx_registry import REPORT,table,require
from jx_figure import Chart,GREY,BLUE,GREEN,RUST
import sys
def row(key,**where):
    v=[a for a in table(REPORT/f"kv_{key}.csv")if all(a[name]==value for name,value in where.items())]
    require(len(v)==1,where)
    return v[0]
def omx():
    chart=Chart("关节共享和历史修正如何影响估力？","四轴实测开发记录  ·  三维力向量 RMSE  ·  六方向等权  ·  误差越低越好")
    for x,label,fold in ((36,"训练已覆盖施力轴","represented"),(550,"训练留出整个施力轴","unseen_axis")):
        chart.panel(x,label,"N  /  从 0 到 2.2，左右同尺度")
        for j,(table0,name,disp,col)in enumerate((("omx","free","全局直接读出",GREY),("omx","hybrid","共享机理加全局历史",BLUE),
                            ("local","pooled","共享关节历史",GREEN),("local","limited","限制历史修正",GREEN),
                            ("blend","variance","按分歧混合，两路各三模型",RUST))):
            if table0=="blend":d=row("blend_results",group=fold,method=name)
            else:d=row(table0+"_summary",panel=fold,method=name)
            f=float(d["vector_rmse_N"])
            chart.row(x,246+62*j,disp,f,2.2,col,f"{f:.3f}")
    return chart.finish("限制历史修正改善了留轴精度。混合模型使两种条件下的误差更接近各自较好的结果。",
           "前四行先计分再平均，末行合成六份预测再计分。多次使用同一开发折，未验证跨设备性能。")
def control():
    chart=Chart("估力和跟踪都有改善，多少能在同一系统上重复？","新 72 个仿真系统  ·  两种未来 × 三个训练种子，均须两种积分密度通过  ·  4030033")
    chart.panel(36,"相对同一 B 不改令","以下各项都以 72 个系统为分母")
    for j,(k,name,c)in enumerate((("force","两段力跟踪每次都改善",GREEN),("task","再保位置、接触与退出",BLUE),
                      ("joint","再保全部逐轴负担",RUST))):
        r=row("repeat_repeat",group="all",method="shared_late",reference="shared_stay",metric=k)
        n=int(r["both_all_seeds"]);chart.row(36,267+93*j,name,n,72,c,f"{n} / 72")
    chart.panel(550,"全程力跟踪误差","RMS  /  N  ·  从 0 到 0.13，越低越好")
    for j,(k,name,c)in enumerate((("local_stack","局部辨识加原规划",GREY),("gru_stack","同物理输入 GRU 加原规划",GREY),
                  ("shared_stay","新 B 只反馈",BLUE),("flat_late","普通残差加新规划",BLUE),("shared_late","共享校正加新规划",GREEN))):
        v=float(row("repeat_means",method=k,group="all")["full_N"])
        chart.row(550,246+j*62,name,v,.13,c,f"{v:.5f}")
    return chart.finish("采用相同规划器时，共享校正和普通残差的差异尚不确定。",
            "左侧要求每次都好，右侧显示系统均值。旧 GRU 与局部辨识没有本批追加的校正训练。")
if __name__=="__main__":
    for k,v in (("mechanism",omx()),("transfer",control())):
        p=REPORT/f"kv_{k}.svg"
        if sys.argv[1:]==["--write"]:
            require(not p.exists(),p.name);p.write_bytes(v.encode())
        require(p.read_bytes()==v.encode(),p.name);print(p.name,len(v))
