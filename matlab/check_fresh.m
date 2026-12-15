% AS-008F. Locked, additional development check. No formal test records.
freshPanel(fileparts(fileparts(mfilename('fullpath'))));

function freshPanel(root)
    % Lock all five estimators before generating new inputs or outcomes.
    models=loadModels(root);
    earlier=ascope.jitter_design();
    d=ascope.jitter_design("fresh");
    use=d.meta.split=="val";
    m=d.meta(use,:);
    n=height(m);
    assert(n==192 && isempty(intersect(earlier.meta.seed,m.seed)));
    assert(isempty(intersect(single(earlier.meta.q0),single(m.q0))));
    assert(nnz(m.strong(1:2:end))==48 && nnz(m.order_only(1:2:end))==48);
    assert(all(m.common+m.duration<=38));
    a=1:2:n; b=a+1;
    cmd=d.command(:,use);
    assert(isequal(m.pair_id(a),m.pair_id(b)) && numel(unique(m.pair_id))==96);
    req=zeros(251,n);
    for j=1:n
        req(:,j)=cmd(m.cut(j)+(-50:200),j);
    end
    req(251,:)=req(250,:);
    assert(isequal(req(51:end,a),req(51:end,b)) && all(req(1:12,:)==m.q0','all'));
    settings=["nominal","inertia075","design280","both","stress"];
    names=["Features","Kernel","Residual","TCN","TCN","TCN","Attn","Attn","Attn"];
    seeds=[0 0 0 5101 5102 5103 5101 5102 5103];
    scores=cell(45,1); pairs=cell(45,1); count=0;
    for scenario=settings
        p=ascope.parameters();
        p.sub=16;
        ratio=m.ratio;
        if any(scenario==["inertia075","both"])
            ratio(:)=.75;
        end
        if any(scenario==["design280","both"])
            p.inner=struct('hz',280);
        end
        profile="nominal";
        if scenario=="stress"
            profile="stress";
        end
        % Only generate the past; derive received history on original clock.
        past=ascope.current_loop(p,req(1:50,:),ratio,m.q0);
        obs=zeros(50,5,n,'single');
        for j=1:n
            prefix=repmat([m.q0(j) 0 0 25],m.cut(j)-51,1);
            state=[prefix; past.a(:,j) past.v(:,j) past.iSense(:,j) past.temp(:,j)];
            o=ascope.observe(d.t(1:m.cut(j)-1),state,4000000+m.seed(j),profile);
            s=(numel(o.q)-49):numel(o.q);
            obs(:,:,j)=single([req(1:50,j) o.q(s) o.w(s) o.age(s) o.repeat(s)]);
        end
        window=struct('past',obs,'plan',single(req(51:250,:)));
        allPred=forecast(models,window);
        assert(isequal(size(allPred),[200 n 9]) && all(isfinite(allPred),'all'));
        hash=ascope.wavehash(single(allPred));
        % Only now continue past the prediction boundary.
        y=ascope.current_loop(p,req,ratio,m.q0);
        assert(isequal(y.q(1:50,:),past.q));
        truth=double(single(y.q(52:251,:)));
        if scenario=="nominal"
            expected=truth;
        elseif scenario=="stress"
            assert(isequal(expected,truth));
        end
        for j=1:9
            pred=allPred(:,:,j);
            err=sqrt(mean((pred-truth).^2,1));
            value=(err(a)+err(b))'/2;
            if j==2
                kernel=value;
            end
            contrast=sqrt(mean(((pred(:,a)-pred(:,b))-(truth(:,a)-truth(:,b))).^2,1))';
            order=sort(value);
            key=table(scenario,names(j),seeds(j),'VariableNames',{'scenario','model','seed'});
            count=count+1;
            detail=table(m.pair_id(a),m.strong(a),m.order_only(a),m.seed(a),m.cut(a), ...
                value,contrast,'VariableNames',{'pair_id','strong','order_only','input_seed','cut','rmse200','contrast200'});
            pairs{count}=[key(ones(96,1),:) detail];
            scores{count}=[key table(mean(value),median(value),order(92),order(end),mean(contrast),hash(j), ...
                'VariableNames',{'rmse200','median200','p95','worst','contrast200','forecast_sha256'})];
            if j==3
                fprintf('%s: residual improves %d of 96 pairs vs kernel.\n',scenario,nnz(value<kernel));
            end
        end
    end
    records=vertcat(pairs{:});
    runs=vertcat(scores{:});
    [ix,out]=findgroups(runs(:,1:2));
    for field=["rmse200","median200","p95","worst","contrast200"]
        out.(field)=splitapply(@mean,runs.(field),ix);
    end
    out.wins_vs_kernel=zeros(height(out),1);
    for j=1:height(out)
        subset=records(records.scenario==out.scenario(j),:);
        selected=subset(subset.model==out.model(j),:);
        base=subset(subset.model=="Kernel",:);
        assert(isequal(selected.pair_id,repmat(base.pair_id,height(selected)/96,1)));
        out.wins_vs_kernel(j)=nnz(mean(reshape(selected.rmse200,96,[]),2)<base.rmse200);
    end
    assert(height(runs)==45 && height(records)==4320 && height(out)==25);
    writetable(runs,fullfile(root,'results','fresh_runs.csv'));
    writetable(records,fullfile(root,'results','fresh_pairs.csv'));
    writetable(out,fullfile(root,'results','fresh_models.csv'));
    disp(out)
end

function models=loadModels(root)
    folder=fullfile(root,'local','forecast_v2');
    [u,y]=ascope.development_windows(root,"v1","train");
    [v,z]=ascope.development_windows(root,"sampled","train");
    joined=struct('past',cat(3,u.past,v.past),'plan',[u.plan v.plan]);
    [~,f,o,plan]=ascope.forecast_inputs(joined,50);
    target=([y z]-plan).*o/.1;
    models.center=mean(f,2);
    models.scale=max(std(f,0,2),1e-6);
    x=(f-models.center)./models.scale;
    models.x=x;
    models.base=mean(target,2);
    delta=target-models.base;
    models.ridge=(delta/(x'*x+eye(288)))*x';
    system=gaussian(x,x)+.01*eye(288);
    models.kernel=delta/system;
    models.residual=(target-(models.base+models.ridge*x))/system;
    for name=["TCN","Attn"]
        for k=1:3
            saved=load(fullfile(folder,name+"_sampled_h50_s"+(5100+k)+".mat"), ...
                'kind','h','trainDomain','seed','model');
            assert(saved.kind==name && saved.trainDomain=="sampled" && saved.h==50 && saved.seed==5100+k);
            models.(name){k}=saved.model;
        end
    end
end

function y=forecast(m,v)
    [x,f,o,plan]=ascope.forecast_inputs(v,50);
    z=(f-m.center)./m.scale;
    K=gaussian(m.x,z);
    linear=m.base+m.ridge*z;
    residual=cat(3,linear,m.base+m.kernel*K,linear+m.residual*K);
    for name=["TCN","Attn"]
        for k=1:3
            residual(:,:,end+1)=ascope.predict_small(m.(name){k},name,x); %#ok<AGROW>
        end
    end
    y=plan+.1*o.*residual;
end

function g=gaussian(a,b)
    g=exp(-max(0,sum(a.^2,1)'+sum(b.^2,1)-2*(a'*b))/(2*size(a,1)));
end
