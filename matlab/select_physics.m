% AS-008U. Fixed physics catalogue. No fitting or scoring on formal trials.
selectFromHistory(fileparts(fileparts(mfilename('fullpath'))));

function selectFromHistory(root)
    started=tic;
    out=fullfile(root,'results');
    folder=fullfile(root,'data','raw','jitter_v2');
    index=fullfile(out,'jitter_manifest.csv');
    frozen=readtable(fullfile(out,'graybox_v1_frozen.csv'),'TextType','string');
    fit=frozen(frozen.model=="backcalc",:);
    assert(height(fit)==1 && fit.selected==1);
    p=rmfield(ascope.parameters(),{'controller','aw','delay','sub'});
    assert(p.revision=="ak60-sim-v1" && p.Ts==0.001);
    p.aw=fit.beta_per_s; p.delay=fit.delay_ticks; p.controller=fit.model;
    % File names are used for loading only. No source, strength, true
    % inertia, pair identity, event clock or column number enters selector.
    cuts=readIndex(index,["cut","local_column"]);
    assert(isequal(cuts.local_column,repmat((1:192)',2,1)));
    [h1,f1]=windows(fullfile(folder,'ideal','val'),cuts.cut(1:192));
    [h2,f2]=windows(fullfile(folder,'sampled','val'),cuts.cut(193:end));
    h=cat(3,h1,h2);
    plan=[f1 f2];
    assert(isequal(h1(:,1,:),h2(:,1,:)) && isequal(f1,f2));

    % No access to future commands while selecting the hypothesis.
    [choice,loss,bias,count]=classifyHistory(p,h);
    winners=table((1:384)',count,choice(:,1),choice(:,2),choice(:,3), ...
        'VariableNames',{'record','fresh','timed_four','timed_two','mean_four'});
    for k=1:4
        winners.("rmse_"+k)=loss(:,k);
        winners.("abs_bias_"+k)=bias(:,k);
    end
    writetable(winners,fullfile(out,'physics_selection_choices.csv'));
    pred=forecast(p,squeeze(h(:,1,:)),plan,choice);
    assert(all(isfinite(pred),'all'));
    % Only the independent scorer reads labels, source and actual load.
    [trace,summary]=evaluateChoices(index,folder,pred,choice,cuts.cut);
    writetable(trace,fullfile(out,'physics_selection_traces.csv'));
    writetable(summary,fullfile(out,'physics_selection_summary.csv'));
    disp(summary(:,{'source','method','strength','n_pairs','n_joint', ...
        'n_source','n_load','q_rmse_rad','tau_rmse_Nm'}));
    fprintf('AS-008U, fresh=%d..%d, elapsed %.2f s\n',min(count),max(count),toc(started));
end

function m=readIndex(path,names)
    opt=delimitedTextImportOptions('NumVariables',20);
    opt.Delimiter=',';
    opt.VariableNamesLine=1;
    opt.VariableNames={'trace_id','pair_id','split','member','seed','q0', ...
        'ratio','cut','duration','common','reversal_sign','strong', ...
        'order_only','obs_seed','source','sub','local_column', ...
        'command_sha256','signals_sha256','truth_sha256'};
    opt.DataLines=[194 385;578 769];
    opt=setvartype(opt,1:20,'string');
    opt=setvartype(opt,[7:10 12:14 16:17],'double');
    opt.SelectedVariableNames=cellstr(names);
    m=readtable(path,opt);
    assert(height(m)==384);
end

function [h,f]=windows(folder,cuts)
    x=load(fullfile(folder,'signals.mat'),'signals','obsFields');
    assert(isequal(x.obsFields([1 2 4]),["command" "angle" "age"]));
    h=zeros(50,3,192); f=zeros(200,192);
    for j=1:192
        c=cuts(j);
        u=x.signals(:,:,j);
        u(1:c-51,:)=NaN;
        u(c:end,2:end)=NaN;
        u(c+200:end,1)=NaN;
        u(:,[3 5:8])=NaN;
        h(:,:,j)=double(u(c-50:c-1,[1 2 4]));
        f(:,j)=double(u(c:c+199,1));
    end
    assert(all(isfinite(h),'all') && all(isfinite(f),'all'));
end

function [choice,loss,bias,count]=classifyHistory(p,h)
    cmd=squeeze(h(:,1,:));
    assert(all(cmd(1:12,:)==cmd(1,:),'all'));
    angle=squeeze(h(:,2,:));
    age=squeeze(h(:,3,:))/p.Ts;
    assert(all(abs(age-round(age))<1e-4 & age>=0,'all'));
    src=(1:50)'-round(age);
    assert(all(diff(src)>=0,'all'));
    valid=src>=1 & [true(1,size(src,2));diff(src)>0];
    count=sum(valid,1)';
    assert(all(count>0));
    n=size(cmd,2);
    loss=zeros(n,4); bias=loss;
    idx=max(src,1)+50*(0:n-1);
    for k=1:4
        y=candidate(k,p,cmd);
        residual=y.a(idx)-angle;
        residual(~valid)=0;
        loss(:,k)=sqrt(sum(residual.^2,1)'./count);
        bias(:,k)=abs(sum(residual,1)')./count;
    end
    assert(all(isfinite(loss),'all') && all(isfinite(bias),'all'));
    [~,four]=min(loss,[],2);
    [~,two]=min(loss(:,1:2),[],2);
    [~,pooled]=min(bias,[],2);
    choice=[four two pooled];
end

function y=candidate(k,p,cmd)
    ratios=[0.5 1 0.5 1];
    inertia=repmat(ratios(k),1,size(cmd,2));
    if k<=2
        p.sub=8;
        y=ascope.rollout(p,cmd,inertia,cmd(1,:));
    else
        p.sub=16;
        y=ascope.current_loop(p,cmd,inertia,cmd(1,:));
    end
end

function pred=forecast(p,h,plan,choice)
    request=[h;plan;plan(end,:)];
    pred=NaN(200,size(h,2),2,3);
    for k=1:4
        used=any(choice==k,2);
        if ~any(used)
            continue
        end
        y=candidate(k,p,request(:,used));
        for j=1:3
            keep=choice(used,j)==k;
            if any(keep)
                pred(:,choice(:,j)==k,:,j)=cat(3,y.q(52:251,keep),y.tau(52:251,keep));
            end
        end
    end
end

function [trace,summary]=evaluateChoices(index,folder,pred,choice,cuts)
    m=readIndex(index,["trace_id","pair_id","split","member","source", ...
        "ratio","strong","cut","truth_sha256"]);
    assert(all(m.split=="val") && isequal(m.cut,cuts));
    assert(isequal(m.source,repelem(["ideal";"sampled"],192)));
    assert(isequal(m.pair_id(1:2:end),m.pair_id(2:2:end)));
    assert(all(m.member(1:2:end)=="A" & m.member(2:2:end)=="B"));
    assert(all(ismember(m.ratio,[0.5 1])));
    labels=zeros(200,384,2);
    for first=[1 193]
        cols=first:first+191;
        x=load(fullfile(folder,m.source(first),'val','truth.mat'),'truth','targetFields');
        assert(isequal(x.targetFields([1 3]),["q" "tau"]));
        assert(isequal(ascope.wavehash(x.truth),m.truth_sha256(cols)));
        for j=1:192
            t=cols(j);
            labels(:,t,:)=reshape(double(x.truth(cuts(t)+(1:200),[1 3],j)),200,1,2);
        end
    end
    methods=["timed_four" "timed_two" "mean_four"];
    trace=table(); summary=table();
    for j=1:3
        z=m(:,{'trace_id','pair_id','source','ratio','strong','member'});
        z.method=repmat(methods(j),384,1);
        z.choice=choice(:,j);
        z.source_hat=repmat("ideal",384,1);
        z.source_hat(z.choice>2)="sampled";
        z.ratio_hat=1-0.5*mod(z.choice,2);
        z.source_ok=z.source==z.source_hat;
        z.load_ok=z.ratio==z.ratio_hat;
        z.joint_ok=z.source_ok & z.load_ok;
        err=pred(:,:,:,j)-labels;
        z.q_rad=sqrt(mean(err(:,:,1).^2,1))';
        z.tau_Nm=sqrt(mean(err(:,:,2).^2,1))';
        trace=[trace;z]; %#ok<AGROW>
        for src=["ideal","sampled"]
            for str=["all","strong","weak"]
                g=z(z.source==src & (str=="all" | z.strong==(str=="strong")),:);
                assert(isequal(g.pair_id(1:2:end),g.pair_id(2:2:end)));
                pair=mean(reshape(g.q_rad,2,[]),1);
                tq=mean(reshape(g.tau_Nm,2,[]),1);
                n=height(g);
                assert(n==96+96*(str=="all") && numel(unique(g.pair_id))==n/2);
                summary=[summary;table(src,methods(j),str,n/2,n, ...
                    sum(g.joint_ok),sum(g.source_ok),sum(g.load_ok), ...
                    mean(g.joint_ok),mean(g.source_ok),mean(g.load_ok), ...
                    mean(pair),max(pair),mean(tq),'VariableNames', ...
                    {'source','method','strength','n_pairs','n_traces', ...
                    'n_joint','n_source','n_load','joint_accuracy','source_accuracy', ...
                    'load_accuracy','q_rmse_rad','q_worst_pair_rad','tau_rmse_Nm'})]; %#ok<AGROW>
            end
        end
    end
    assert(height(trace)==1152 && height(summary)==18);
end
