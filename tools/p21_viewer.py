"""Build the offline paired comparison viewer solely from published score tables."""
from pathlib import Path
import csv
import argparse
import json

ROOT=Path(__file__).resolve().parents[1]
PAGE=ROOT/"docs/P21可辨识性引导消融.html"


def render():
    data={}
    for name in ("main","hold","extra","shift"):
        base=ROOT/"results"/("p21_"+name)
        panels={}
        with Path(str(base)+"_summary.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                panel=row["panel"]
                if panel not in ("all","L1","L2","L3b","L4a","stress_ref","stress"):
                    continue
                panels.setdefault(panel,{"values":{},"comparisons":[]})
                cols=("dq_mrad","q_mrad","i_A","shaft_Nm" if name=="extra" else "tau_Nm","regret")
                panels[panel]["values"][row["model"]]=[round(float(row[k]),6) for k in cols]
        with Path(str(base)+"_pairs.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                panel=row["panel"]
                if panel in panels and row["metric"]=="dq_mrad" and row["model"].endswith("guided"):
                    panels[panel]["comparisons"].append([row["model"],row["reference"],
                       *[round(float(row[k]),6) for k in ("difference","lo","hi")]])
        data[name]=panels
    return HTML.replace("__JSON__",json.dumps(data,separators=(",",":"))).encode()


HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ActuatorScope · 可辨识性引导消融</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f0;color:#163846;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto;padding:28px 22px}header,.form{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;color:#076858}
h1{font-size:clamp(24px,4vw,35px);letter-spacing:-.03em;margin:12px 0 6px}p{color:#516472;margin:4px 0 13px}
h2{font-size:18px;margin:0 0 6px}.box{padding:18px 20px;margin:14px 0;background:#fff;border:1px solid #dce4df;border-radius:12px}
select{font:inherit;font-weight:600;color:#163846;padding:7px 9px;border:1px solid #bdceca;border-radius:6px;max-width:100%;background:white}
small{font-size:13px;color:#546a73}.form{justify-content:start;gap:8px 18px}
.r{display:grid;grid-template-columns:185px 1fr 237px;gap:10px;padding:7px 0;align-items:center;border-bottom:1px solid #e7efeb}
.r span:last-child{text-align:right}.axis{position:relative;background:#f2f6f5;height:21px;border-radius:3px}
.axis:after{position:absolute;content:"";left:50%;width:1px;height:100%;background:#68797b}
.line{position:absolute;top:9px;height:3px}.dot{height:11px;width:11px;border-radius:50%;position:absolute;top:5px;margin-left:-5px;z-index:1}
.key{font-size:13px}.grid{overflow:auto}table{white-space:nowrap;border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;padding:6px;border-bottom:1px solid #e3eae7}th:first-child,td:first-child{text-align:left}
.pick{background:#e2f5ee;color:#005d4f;font-weight:650}.tag{font-weight:bold;letter-spacing:.08em}
@media(max-width:690px){main{padding:15px 10px}.box{padding:12px}.r{grid-template-columns:1fr auto;gap:4px;font-size:12px}.axis{grid-column:1/3;grid-row:2}th,td{font-size:12px}select{font-size:14px}}
</style><main>
<header><span class="tag">ACTUATORSCOPE · P21</span><span>单轴合成开发组　/　无计算截止</span></header>
<h1>物理信息改变了动作差预测吗？</h1>
<p>同一段历史，七条未执行指令。看六个候选相对锚点的负载角增量预测误差。所有方法先按父组配对，负值有利于当前选中的模型。</p>
<div class="form"><label>实验 <select id="suite"><option value="main">原联合读出</option><option value="hold">逐层排除训练</option><option value="extra">门控与投票复查</option><option value="shift">独立父摩擦诊断</option></select></label>
<label>分组 <select id="level"></select></label><label>比较模型 <select id="method"></select></label></div>
<section class="box"><h2 id="heading"></h2><p id="note"></p>
<div id="chart"></div><small id="scale"></small>
<p class="key">点为平均差。横线为逐项 95% 整父配对区间，竖线为零。绿色表示整个区间在零左侧，橙色在右侧，灰色跨零。多重比较和训练种子差异见原表。</p></section>
<section class="box"><h2>逐模型误差</h2><small>每列越小越好。七案遗憾指按模型选出的计划相对同段事后最优计划的额外跟踪误差。没有实际重规划。</small><div class="grid"><table><thead><tr><th>方法</th><th>动作差<br>mrad</th><th>位置<br>mrad</th><th>电流<br>A</th><th>轴矩<br>N·m</th><th>遗憾<br>mrad</th></tr></thead><tbody id="tbl"></tbody></table></div></section>
<small>大型和小型分别约 145 万和 20 万参数。同信息融合将机制能量直接送入普通 Transformer。逐层排除只比较小型编码器。投票模型只能改变四个世界的权重。开发数据不构成硬件证据。</small>
</main><script>
const data=__JSON__,id=x=>document.getElementById(x),S=id('suite'),L=id('level'),M=id('method');
const label={all:'四层等权',L1:'线性双惯量',L2:'非线性双惯量',L3b:'非线性三惯量',L4a:'电磁与 FOC',stress_ref:'参考摩擦',stress:'速度相关摩擦'};
const desc={main:'混合训练。主对照为大型引导与同信息融合。',hold:'只用另外三层训练。四层等权是四个不同折的合并统计。',extra:'看到原结果后追加的消融和读出变更，仅用于机制诊断。',shift:'其他 256 个模拟父，两种摩擦条件共用同一批父组。'};
const ren={grid:'物理混合',physical:'物理混合',uniform:'世界等权',single:'单个世界',guided:'完整引导',matched:'同信息融合',gru:'GRU',plain:'普通查询',shift:'错移时间',no_gate:'去门控',no_bias:'去偏置',unprojected:'未投影',average:'固定门控',rotated:'错配门控',gru_gate:'GRU 加门控',gru_both:'GRU 加两项引导',linear_vote:'线性投票'};
function modelTitle(s){let j=s.indexOf('_');if(j<0)return ren[s]||s;return ({small:'小型',base:'大型',gate:'复查',vote:'投票'}[s.slice(0,j)]||'')+' · '+ren[s.slice(j+1)]}
function options(list,fn){return list.map(k=>'<option value="'+k+'">'+fn(k)+'</option>').join('')}
function suite(){L.innerHTML=options(Object.keys(data[S.value]),k=>label[k]);level()}
function level(){const keep=M.value;const keys=[...new Set(data[S.value][L.value].comparisons.map(r=>r[0]))].reverse();
 M.innerHTML=options(keys,modelTitle);if(keys.includes(keep))M.value=keep;else M.value=keys.includes('base_guided')?'base_guided':keys[0];draw()}
function draw(){const z=data[S.value][L.value],a=z.comparisons.filter(r=>r[0]===M.value);
 const radius=1.12*Math.max(...a.flatMap(r=>[Math.abs(r[3]),Math.abs(r[4])])),at=x=>50+50*x/radius;
 id('heading').textContent=modelTitle(M.value)+' 减各对照，单位 mrad';id('note').textContent=desc[S.value]+' 每组 256 个父，三种训练种子。';
 id('chart').innerHTML=a.map(([m,n,d,lo,hi])=>{let color=hi<0?'#007963':lo>0?'#ab4d21':'#708697';
 return '<div class="r"><span>'+modelTitle(n)+'</span><div class="axis"><i class="line" style="left:'+at(lo)+'%;width:'+(at(hi)-at(lo))+'%;background:'+color+'"></i><i class="dot" style="left:'+at(d)+'%;background:'+color+'"></i></div><span>'+d.toFixed(3)+' ['+lo.toFixed(3)+', '+hi.toFixed(3)+']</span></div>'}).join('');
 id('scale').textContent='横轴范围 ±'+radius.toFixed(3)+' mrad，随分组调整。';
 id('tbl').innerHTML=Object.entries(z.values).sort((a,b)=>a[1][0]-b[1][0]).map(([k,v])=>'<tr class="'+(k===M.value?'pick':'')+'"><td>'+modelTitle(k)+'</td>'+v.map(x=>'<td>'+x.toFixed(4)+'</td>').join('')+'</tr>').join('')}
S.onchange=suite;L.onchange=level;M.onchange=draw;suite()
</script></html>
"""


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    x=render()
    if args.write:
        PAGE.write_bytes(x)
    assert PAGE.read_bytes()==x
    print("PASS viewer")
