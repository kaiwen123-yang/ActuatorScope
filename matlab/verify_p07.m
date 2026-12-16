function verify_p07(folder)
% AS-P07V. Independent tables and figure from publicly released CSV only.
% From repository root after authorized scoring: addpath('matlab'); verify_p07()
if nargin==0
    folder=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
end
rd=@(tag) readtable(fullfile(folder,"p07_score"+tag+".csv"), ...
    'TextType','string','VariableNamingRule','preserve');
draws=readtable(fullfile(folder,'p07_draws.csv'),'VariableNamingRule','preserve');
parentNames=compose("P07_%03d",(1:64)');
assert(isequal(string(draws.Properties.VariableNames)',parentNames));
w=table2array(draws);
assert(isequal(size(w),[2000 64]) && all(w==fix(w) & w>=0,'all') && all(sum(w,2)==64));
w=w/64;
a=rd(""); p=rd("_parents"); runs=rd("_runs"); c=rd("_comparisons");
g=rd("_gains"); fail=rd("_failures"); checks=rd("_checks");
assert(isequal([height(a) height(p) height(runs) height(c) height(g) height(fail) height(checks)], ...
    [432 18432 1044 4284 3480 696 58]));
assert(numel(unique(checks.policy+"|"+checks.model+"|"+checks.seed))==58);
assert(all(checks.invalid==0 & checks.decisions==4096) && all(fail.invalid==0));
assert(all(a.parents==64 & a.histories==512+512*(a.group=="all")));
assert(all(p.parents==64 & p.histories==512));
assert(isequal(unique(p.parent_id),parentNames));
fields=["regret","friction_mae","q_all","centered","pair_gap","tracking","cost_mae"];
keys=a.policy+"|"+a.model+"|"+a.view+"|"+a.group+"|"+a.controller;
assert(numel(unique(keys))==height(a));
[ok,ai]=ismember(p.policy+"|"+p.model+"|"+p.view+"|"+p.group+"|"+p.controller,keys);
assert(all(ok) && ~any(p.group=="all"));
[ok,pi0]=ismember(p.parent_id,parentNames);
assert(all(ok));
idx=sub2ind([64 height(a)],pi0,ai);
assert(numel(unique(idx))==height(p));
cube=nan(64,height(a),numel(fields));
for k=1:numel(fields)
    column=nan(64,height(a));
    column(idx)=p.(fields(k));
    cube(:,:,k)=column;
end
for i=find(a.group=="all")'
    two=a.model==a.model(i) & a.policy==a.policy(i) & a.view==a.view(i) & ...
        a.controller==a.controller(i) & a.group~="all";
    assert(nnz(two)==2);
    cube(:,i,:)=mean(cube(:,two,:),2);
end
assert(all(isfinite(cube),'all'));
for i=find(a.controller=="equal")'
    both=a.model==a.model(i) & a.policy==a.policy(i) & a.view==a.view(i) & ...
        a.group==a.group(i) & a.controller~="equal";
    assert(nnz(both)==2);
    check(cube(:,i,:),mean(cube(:,both,:),2));
end
for k=1:numel(fields)
    v=cube(:,:,k);
    [low,high]=limits(w,v);
    check(mean(v,1)',a.(fields(k)));
    check(low,a.(fields(k)+"_lo")); check(high,a.(fields(k)+"_hi"));
end
% Rebuild seed means, the reported averages of seed P95s, and maxima.
runKeys=runs.policy+"|"+runs.model+"|"+runs.view+"|"+runs.group+"|"+runs.controller;
assert(numel(unique(runKeys+"|"+runs.seed))==height(runs));
for i=1:height(a)
    rows=runKeys==keys(i);
    assert(nnz(rows)==a.seeds(i));
    check(mean(runs{rows,fields},1),a{i,fields});
    check(mean(runs{rows,fields+"_p95"},1),a{i,fields+"_p95"});
    check(max(runs{rows,fields+"_worst"},[],1),a{i,fields+"_worst"});
end
check(runs.regret,runs.tracking-runs.oracle);
check(runs.pair_gap,sqrt(2.5)*runs.centered);
check(runs.benefit_fixed,runs.fixed-runs.tracking);
check(runs.benefit_zero,runs.zero_gain-runs.tracking);
% Reconstruct per-gain totals and counts; choices are per controller.
gainKey=g.policy+"|"+g.model+"|"+g.view+"|"+g.group+"|"+g.controller+"|"+g.seed;
failureKey=fail.policy+"|"+fail.model+"|"+fail.view+"|"+fail.group+"|"+fail.controller+"|"+fail.seed;
assert(numel(unique(failureKey))==height(fail));
[ok,ix]=ismember(failureKey,runKeys+"|"+runs.seed);
assert(all(ok));
[ok,which]=ismember(gainKey,failureKey);
assert(all(ok));
[ok,level]=ismember(g.gain,[0 .2 .4 .6 .85]);
assert(all(ok));
map=zeros(height(fail),5); map(sub2ind(size(map),which,level))=1:height(g);
assert(all(map>0,'all'));
check(sum(g.picked(map),2),fail.histories);
check(sum(g.oracle_count(map),2),fail.histories);
check(mean(g.q_rmse(map),2),runs.q_all(ix));
check(mean(g.cost_mae(map),2),runs.cost_mae(ix));
check(g.tracking(map(:,5)),runs.fixed(ix));
check(g.tracking(map(:,1)),runs.zero_gain(ix));
check(fail.regret,runs.regret_worst(ix));
check(fail.misses./fail.histories,runs.miss(ix));
check(fail.worse_fixed./fail.histories,runs.worse_fixed(ix));
% Matched differences ordered as the left method minus the reference.
suffix="|"+c.view+"|"+c.group+"|"+c.controller;
[ok,i]=ismember(c.policy+"|"+c.model+suffix,keys); assert(all(ok));
[ok,j]=ismember(c.ref_policy+"|"+c.reference+suffix,keys); assert(all(ok));
[ok,k]=ismember(c.metric,fields); assert(all(ok));
flat=reshape(cube,64,[]);
left=flat(:,i+(k-1)*height(a)); right=flat(:,j+(k-1)*height(a));
delta=left-right;
assert(height(unique(c(:,["policy","model","ref_policy","reference","view","group","controller","metric"])))==height(c));
check(mean(left,1)',c.result); check(mean(right,1)',c.baseline);
check(mean(delta,1)',c.delta);
[lo,hi]=limits(w,delta);
check(lo,c.lo); check(hi,c.hi);
% Decimal export can shift differences across the 1e-9 tie boundary.
err=1e-11*(abs(left)+abs(right))+1e-14;
assert(all(sum(delta+err< -1e-9,1)'<=c.better & c.better<=sum(delta-err< -1e-9,1)'));
assert(all(sum(delta-err>1e-9,1)'<=c.worse & c.worse<=sum(delta+err>1e-9,1)'));
fprintf('PASS %d parent rows, %d summaries, %d runs, %d paired comparisons, %d gain rows.\n', ...
    height(p),height(a),height(runs),height(c),height(g));
plotResults(folder,a,c);
end

function check(a,b)
assert(isequal(size(a),size(b)) && all(isfinite(a),'all') && all(isfinite(b),'all'));
assert(max(abs(a-b),[],'all')<1e-7,'CSV aggregation mismatch.');
end

function [lo,hi]=limits(w,x)
% Match NumPy linear quantiles for a 2000-replicate distribution.
lo=zeros(size(x,2),1); hi=lo;
rank=1+(size(w,1)-1)*[.025 .975];
f=(rank-floor(rank))';
for b=1:128:size(x,2)
    cols=b:min(b+127,size(x,2));
    sorted=sort(w*x(:,cols),1);
    values=(1-f).*sorted(floor(rank),:)+f.*sorted(ceil(rank),:);
    lo(cols)=values(1,:)'; hi(cols)=values(2,:)';
end
end

function plotResults(folder,a,c)
font='Microsoft YaHei';
fig=figure('Visible','off','Color','w','Units','pixels','Position',[40 40 1590 1010]);
guard=onCleanup(@()close(fig));
theme(fig,'light');
navy=[.09 .17 .25]; slate=[.25 .33 .41];
label(fig,[.047 .911 .91 .062],'留出反馈控制器下的增益选择与摩擦辨识',23,navy,'bold',font);
label(fig,[.048 .866 .91 .045], ...
    '单轴仿真   /   64 个独立父试验   /   标称观测   /   PI 与差分控制器分别选择后等权合并   /   点为均值，线为整父重采样 95% 区间',13,slate,'normal',font);
models=["full","wide2","wide6","gru","naid"];
names=["完整模型","灰箱 · 2 步","灰箱 · 6 步","GRU","NA 编码器"];
z=a(a.view=="nominal" & a.controller=="equal" & a.policy=="value",:);
for k=1:2
    if k==1
        group="novel"; metric="regret"; titleText='A   未见摩擦律下的选择损失'; units='相对事后最优的跟踪误差增量（mrad）';
    else
        group="seen"; metric="friction_mae"; titleText='B   同类摩擦律下的倍率误差'; units='摩擦倍率的平均绝对误差（无量纲）';
    end
    t=z(z.group==group,:);
    [ok,ix]=ismember(models,t.model); assert(all(ok));
    values=t{ix,[metric metric+"_lo" metric+"_hi"]};
    draw(fig,k,titleText,units,names,values,false,font);
end
d=c(c.view=="nominal" & c.controller=="equal" & c.group=="novel" & ...
    c.metric=="regret" & c.policy=="value" & c.model=="full",:);
t=d(d.ref_policy=="value",:);
[ok,ix]=ismember(["nosoft","hard","nogap","plain"],t.reference); assert(all(ok));
draw(fig,3,'C   去掉或替换模型部件','选择损失差（完整模型 − 对应变体，mrad）', ...
    ["无软正交","硬正交","无决策项","两项均无"],t{ix,["delta","lo","hi"]},true,font);
t=d(d.reference=="full",:);
[ok,ix]=ismember(["fixed","random","info","zero"],t.ref_policy); assert(all(ok));
draw(fig,4,'D   更换预标定策略','选择损失差（价值选择 − 对应策略，mrad）', ...
    ["固定激励","随机激励","信息准则","无预标定"],t{ix,["delta","lo","hi"]},true,font);
label(fig,[.047 .048 .92 .042], ...
    'A、B 均使用价值选择预标定，数值越小越好。C、D 均取未见摩擦律，负差值表示完整模型或价值选择损失更低。',12,slate,'normal',font);
label(fig,[.047 .011 .92 .039], ...
    '各面板横轴独立缩放。虚线标记零差。置信区间仅反映本批父试验的变化，未校正多重比较。NA 表示 NeuralActuator。',11,slate,'normal',font);
exportgraphics(fig,fullfile(folder,'p07_results.png'),'Resolution',135,'Padding',32,'BackgroundColor','white');
end

function draw(fig,k,heading,units,names,v,diffPanel,font)
x0=.048+.48*mod(k-1,2); top=.804-.375*(k>2);
navy=[.09 .17 .25]; gray=[.32 .39 .47];
label(fig,[x0 top .45 .05],heading,16,navy,'bold',font);
label(fig,[x0 top-.032 .45 .04],units,12,gray,'normal',font);
ax=axes(fig,'Units','normalized','Position',[x0+.091 top-.285 .266 .235]);
hold(ax,'on');
n=numel(names);
set(ax,'FontName',font,'FontSize',11,'Color','w','YDir','reverse','YTick',[], ...
    'XColor',gray,'YColor','none','TickDir','out','Box','off','XGrid','on','GridAlpha',.12);
lo=min(v(:,2)); hi=max(v(:,3));
if diffPanel, lo=min(lo,0); hi=max(hi,0); end
span=max(hi-lo,1e-8);
left=lo-.08*span; right=hi+.08*span;
if ~diffPanel, left=max(left,0); end
xlim(ax,[left right]); ylim(ax,[.5 n+.5]);
width=right-left;
if diffPanel, xline(ax,0,'--','Color',gray,'LineWidth',1.2); end
places=min(7,max(3,ceil(-log10(span))+2));
for i=1:n
    color=[.22 .40 .56];
    if ~diffPanel && i==1, color=[.0 .46 .41]; end
    if diffPanel
        if v(i,3)<0, color=[.0 .46 .41]; elseif v(i,2)>0, color=[.75 .30 .16]; end
    end
    plot(ax,v(i,2:3),[i i],'-','Color',color,'LineWidth',2.6);
    plot(ax,v(i,1),i,'o','MarkerSize',9,'MarkerFaceColor',color,'MarkerEdgeColor','white','LineWidth',1);
    text(ax,left-.05*width,i,names(i),'HorizontalAlignment','right','FontName',font, ...
        'FontSize',12,'Color',navy,'Interpreter','none','Clipping','off');
    if diffPanel && v(i,1)>0
        txt=sprintf('+%.*f',places,v(i,1));
    else
        txt=sprintf('%.*f',places,v(i,1));
    end
    text(ax,right+.045*width,i,txt,'HorizontalAlignment','left','FontName',font, ...
        'FontSize',11,'FontWeight','bold','Color',color,'Interpreter','none','Clipping','off');
end
ax.XAxis.Exponent=0;
step=10^floor(log10(width/4));
candidate=step*[1 1.5 2 2.5 3 4 5 6 8 10];
step=candidate(find(candidate>=width/4,1));
ax.XTick=(ceil(left/step):floor(right/step))*step;
ax.XTickLabelRotation=0;
end

function label(fig,pos,str,sz,color,weight,font)
annotation(fig,'textbox',pos,'String',str,'Interpreter','none','EdgeColor','none', ...
    'FontName',font,'FontSize',sz,'FontWeight',weight,'Color',color, ...
    'HorizontalAlignment','left','VerticalAlignment','middle','Margin',0);
end
