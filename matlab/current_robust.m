% AS-009R. CPU-only exploratory current ablation under mixed observation noise.
% Run from the repository root with run('matlab/current_robust.m').
assessRobust(fileparts(fileparts(mfilename('fullpath'))));

function assessRobust(root)
    timer=tic;
    cpu0=cputime;
    folder=fullfile(root,'data','raw','continuous_v3');
    out=fullfile(root,'results');
    profiles=["nominal","stress"];
    targets=["angle_rad","torque_Nm"];
    modes=["base","full","gate"];
    jobs=cell(5,1);
    mem0=processMemory();
    A=load(fullfile(folder,'train','signals.mat'),'past','stress','plan');
    B=load(fullfile(folder,'train','truth.mat'),'truth');
    assert(isequal(size(A.past),size(A.stress),[200 8 768]) && isequal(size(B.truth),[200 3 768]));
    % Two observation profiles for each training trace, one physical target.
    [f,ori,plan]=features(cat(3,A.past,A.stress),[A.plan A.plan]);
    y=[(double(squeeze(B.truth(:,1,:)))-plan(:,1:768))/0.1;double(squeeze(B.truth(:,3,:)))];
    labels=[y y].*ori;
    assert(isequal(ori(1:768),ori(769:end)) && isequal(labels(:,1:768),labels(:,769:end)));
    assert(isequal(size(labels),[400 1536]) && all(isfinite(labels),'all'));
    models=cell(1,2);
    for j=1:2
        t=tic;
        u=cputime;
        before=processMemory();
        model=fitMixed(f{j},labels);
        wall=toc(t);
        cpu=cputime-u;
        bytes=whos('model');
        jobs{j}=resources("fit_"+modes(j),1536,wall,cpu,before,processMemory(),bytes.bytes);
        models{j}=model;
    end

    % Freeze both fits. The third readout blends them without refitting.
    V=load(fullfile(folder,'val','signals.mat'),'past','stress','plan');
    assert(isequal(size(V.past),size(V.stress),[200 8 384]));
    pred=zeros(200,384,2,3,2);
    hashes=strings(2,3,2);
    trust=zeros(384,2);
    for r=1:2
        t=tic;
        u=cputime;
        before=processMemory();
        if r==1
            h=V.past;
        else
            h=V.stress;
        end
        [f,ori,plan]=features(h,V.plan);
        blend=reliability(h);
        assert(all(blend>=0 & blend<=1) && isequal(blend(1:2:end),blend(2:2:end)));
        trust(:,r)=blend';
        forecast=zeros(400,384,3);
        for j=1:2
            forecast(:,:,j)=predictResidual(models{j},f{j});
        end
        forecast(:,:,3)=forecast(:,:,1)+blend.*(forecast(:,:,2)-forecast(:,:,1));
        for j=1:3
            pred(:,:,1,j,r)=plan+0.1*ori.*forecast(1:200,:,j);
            pred(:,:,2,j,r)=ori.*forecast(201:400,:,j);
        end
        wall=toc(t);
        cpu=cputime-u;
        jobs{2+r}=resources("predict_"+profiles(r),384,wall,cpu,before,processMemory(),0);
        for j=1:3
            for k=1:2
                hashes(k,j,r)=ascope.wavehash(single(pred(:,:,k,j,r)));
            end
        end
    end
    assert(all(isfinite(pred),'all'));
    % Identities and validation labels are consulted only for auditing and scoring.
    Z=load(fullfile(folder,'val','truth.mat'),'truth','meta');
    tr=load(fullfile(folder,'train','truth.mat'),'meta');
    assert(isempty(intersect(tr.meta.parent_id,Z.meta.parent_id)) && ...
        numel(unique(tr.meta.parent_id))==192 && numel(unique(Z.meta.parent_id))==96);
    m=Z.meta;
    a=1:2:383;
    b=a+1;
    assert(isequal(size(Z.truth),[200 3 384]) && height(m)==384);
    assert(isequal(m.moving(a),m.moving(b)) && isequal(m.pair_id(a),m.pair_id(b)) && ...
        isequal(m.parent_id(a),m.parent_id(b)) && nnz(m.moving(a))==96);
    assert(isequal(m.parent_id(1:192),m.parent_id(193:end)));
    tags=m(a,["parent_id","pair_id","moving","strong","order_only"]);
    truth=double(permute(Z.truth(:,[1 3],:),[1 3 2]));
    prev=readtable(fullfile(out,'current_features.csv'),'TextType','string');
    parts=cell(12,1);
    totals=cell(36,1);
    panel=0;
    seq=0;
    for r=1:2
        for k=1:2
            base=pairedMetric(pred(:,:,k,1,r),truth(:,:,k));
            for j=1:3
                [value,contrast]=pairedMetric(pred(:,:,k,j,r),truth(:,:,k));
                key=table(profiles(r),targets(k),modes(j), ...
                    'VariableNames',{'profile','target','features'});
                weights=trust(a,r);
                if j==1
                    weights(:)=0;
                elseif j==2
                    weights(:)=1;
                end
                panel=panel+1;
                parts{panel}=[key(ones(192,1),:) tags table(value,contrast,value-base,weights, ...
                    'VariableNames',{'rmse200','contrast200','change_vs_base','full_weight'})];
                for motion=["all","rest","moving"]
                    use=motion=="all" | logical(tags.moving)==(motion=="moving");
                    v=value(use);
                    sorted=sort(v);
                    n=numel(v);
                    seq=seq+1;
                    fromI=prev(prev.profile==profiles(r) & prev.target==targets(k) & ...
                        prev.motion==motion & prev.features==modes(min(j,2)),:);
                    assert(height(fromI)==1 && fromI.pairs==n);
                    p95=sorted(ceil(0.95*n));
                    totals{seq}=[key table(motion,n,numel(unique(tags.parent_id(use))), ...
                        mean(v),median(v),p95,sorted(end),mean(contrast(use)), ...
                        nnz(v<base(use)),mean(v-base(use)),mean(weights(use)), ...
                        fromI.features,mean(v)-fromI.rmse200,p95-fromI.p95,hashes(k,j,r), ...
                        'VariableNames',{'motion','pairs','parents','rmse200','median200', ...
                        'p95','worst','contrast200','wins_vs_base','change_vs_base','mean_full_weight', ...
                        'nominal_fit_features','change_vs_nominal_fit','p95_change_vs_nominal_fit','full_forecast_sha256'})];
                end
            end
        end
    end
    detail=vertcat(parts{:});
    outcomes=vertcat(totals{:});
    assert(height(detail)==2304 && height(outcomes)==36);
    writetable(detail,fullfile(out,'current_robust_pairs.csv'));
    writetable(outcomes,fullfile(out,'current_robust.csv'));
    jobs{5}=resources("pipeline",768+384,toc(timer),cputime-cpu0,mem0,processMemory(),0);
    usage=vertcat(jobs{:});
    % Preserve the published timing snapshot on repeat runs.
    resourcesDir=fullfile(root,'local','compute');
    if ~isfolder(resourcesDir), mkdir(resourcesDir); end
    writetable(usage,fullfile(resourcesDir,'current_robust_last.csv'));
    snapshot=fullfile(out,'current_robust_resources.csv');
    if ~isfile(snapshot), writetable(usage,snapshot); end
    disp(outcomes(outcomes.motion=="all",["profile","target","features","rmse200", ...
        "p95","contrast200","wins_vs_base","mean_full_weight"]));
    disp(usage)
end

function [f,ori,plan]=features(history,ref)
    d=struct('past',history(end-49:end,1:5,:),'plan',ref);
    [~,ordinary,ori,plan]=ascope.forecast_inputs(d,50);
    n=size(plan,2);
    assert(isequal(size(ordinary),[37 n]) && isequal(plan(:,1:2:end),plan(:,2:2:end)));
    i=double(reshape(history(end-49:end,6,:),50,n)).*ori;
    extra=[i(end,:);mean(i(end-4:end,:),1);mean(i(end-14:end,:),1); ...
        mean(i,1);mean(i.^2,1);mean(i.*linspace(-1,1,50)',1)];
    for ticks=[4 16]
        w=exp((-49:0)/ticks);
        extra=[extra;w*i/sum(w)]; %#ok<AGROW>
    end
    f={ordinary,[ordinary;extra]};
    assert(isequal(size(f{2}),[45 n]) && all(isfinite(f{2}),'all'));
end

function g=reliability(past)
    % Only packet age and repeat flags in the last ten received samples.
    age=1000*double(reshape(past(end-9:end,4,:),10,[]));
    repeated=reshape(past(end-9:end,5,:),10,[]);
    assert(all(age>=0,'all') && all(repeated==0 | repeated==1,'all'));
    g=mean((repeated==0).*max(0,1-max(0,age-1)/5),1);
end

function model=fitMixed(f,y)
    % Each view has weight 1/2. The effective sample count stays at 768.
    model.center=mean(f,2);
    model.scale=max(sqrt(sum((f-model.center).^2,2)/(size(f,2)-2)),1e-6);
    z=(f-model.center)./model.scale;
    model.z=z;
    model.base=mean(y,2);
    n=size(z,2);
    model.ridge=((y-model.base)/(z'*z+2*eye(n)))*z';
    residual=y-(model.base+model.ridge*z);
    model.weight=residual/(gaussian(z,z)+0.02*eye(n));
    assert(all(isfinite(model.weight),'all'));
end

function m=processMemory()
    m=NaN;
    if ispc
        info=memory;
        m=info.MemUsedMATLAB/(1024^2);
    end
end

function x=resources(stage,columns,wall_s,cpu_s,before_MiB,after_MiB,fitted_bytes)
    x=table(stage,columns,wall_s,cpu_s,before_MiB,after_MiB,fitted_bytes);
end

function result=predictResidual(model,f)
    z=(f-model.center)./model.scale;
    result=model.base+model.ridge*z+model.weight*gaussian(model.z,z);
    assert(all(isfinite(result),'all'));
end

function k=gaussian(a,b)
    d2=sum(a.^2,1)'+sum(b.^2,1)-2*(a'*b);
    k=exp(-max(0,d2)/(2*size(a,1)));
end

function [value,contrast]=pairedMetric(pred,target)
    assert(isequal(size(pred),size(target)) && size(pred,1)==200 && mod(size(pred,2),2)==0);
    err=pred-target;
    perTrace=sqrt(mean(err.^2,1));
    value=mean(reshape(perTrace,2,[]),1)';
    contrast=sqrt(mean((err(:,1:2:end)-err(:,2:2:end)).^2,1))';
end
