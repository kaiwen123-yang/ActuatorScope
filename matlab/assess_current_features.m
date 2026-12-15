% AS-009I. Fixed development ablations of received current, CPU only.
% Run from project root with run('matlab/assess_current_features.m').
assessCurrent(fileparts(fileparts(mfilename('fullpath'))));

function assessCurrent(root)
    folder=fullfile(root,'data','raw','continuous_v3');
    methods=["base","full","last","lag5","recent45"];
    profiles=["nominal","stress"];
    A=load(fullfile(folder,'train','signals.mat'),'past','plan');
    B=load(fullfile(folder,'train','truth.mat'),'truth');
    assert(isequal(size(A.past),[200 8 768]) && isequal(size(B.truth),[200 3 768]));
    [f,ori,plan]=features(A.past,A.plan,methods);
    % Joint linear solves with independent output rows. q is a residual
    % relative to the known plan. Shaft torque is a separate direct target.
    y=[(double(squeeze(B.truth(:,1,:)))-plan)/0.1;double(squeeze(B.truth(:,3,:)))].*ori;
    assert(isequal(size(y),[400 768]) && all(isfinite(y),'all'));
    models=cell(1,numel(methods));
    for j=1:numel(methods)
        models{j}=fitResidual(f{j},y);
    end
    % Validation inputs only. Do not query identities or labels before
    % locking both sets of 200-step predictions and computing their hashes.
    V=load(fullfile(folder,'val','signals.mat'),'past','stress','plan');
    assert(isequal(size(V.past),size(V.stress),[200 8 384]));
    pred=zeros(200,384,2,numel(methods),2);
    hashes=strings(2,numel(methods),2);
    for r=1:2
        if r==1
            history=V.past;
        else
            history=V.stress;
        end
        [f,ori,plan]=features(history,V.plan,methods);
        for j=1:numel(methods)
            result=predictResidual(models{j},f{j});
            pred(:,:,1,j,r)=plan+0.1*ori.*result(1:200,:);
            pred(:,:,2,j,r)=ori.*result(201:400,:);
            for k=1:2
                hashes(k,j,r)=ascope.wavehash(single(pred(:,:,k,j,r)));
            end
        end
    end
    assert(all(isfinite(pred),'all'));
    Z=load(fullfile(folder,'val','truth.mat'),'truth','meta');
    m=Z.meta;
    a=1:2:383;
    b=a+1;
    assert(isequal(size(Z.truth),[200 3 384]) && height(m)==384);
    assert(isequal(m.moving(a),m.moving(b)) && isequal(m.pair_id(a),m.pair_id(b)) && ...
        isequal(m.parent_id(a),m.parent_id(b)) && numel(unique(m.parent_id))==96);
    assert(~any(m.moving(1:192)) && all(m.moving(193:end)));
    assert(isequal(sort(m.parent_id(a(1:96))),sort(m.parent_id(a(97:end)))));
    assert(isequal(m.order_only(a),m.order_only(b)) && nnz(m.order_only(a))==96);
    tags=m(a,["parent_id","pair_id","moving","strong","order_only"]);
    truth=double(permute(Z.truth(:,[1 3],:),[1 3 2]));
    outputs=["angle_rad","torque_Nm"];
    parts=cell(20,1);
    totals=cell(60,1);
    panel=0;
    seq=0;
    for r=1:2
        for k=1:2
            base=pairedMetric(pred(:,:,k,1,r),truth(:,:,k));
            for j=1:numel(methods)
                [value,contrast]=pairedMetric(pred(:,:,k,j,r),truth(:,:,k));
                key=table(profiles(r),outputs(k),methods(j), ...
                    'VariableNames',{'profile','target','features'});
                panel=panel+1;
                parts{panel}=[key(ones(192,1),:) tags table(value,contrast,value-base, ...
                    'VariableNames',{'rmse200','contrast200','change_vs_base'})];
                for motion=["all","rest","moving"]
                    use=motion=="all" | logical(tags.moving)==(motion=="moving");
                    v=value(use);
                    sorted=sort(v);
                    n=numel(v);
                    seq=seq+1;
                    totals{seq}=[key table(motion,n,numel(unique(tags.parent_id(use))), ...
                        mean(v),median(v),sorted(ceil(0.95*n)),sorted(end),mean(contrast(use)), ...
                        nnz(v<base(use)),mean(v-base(use)),hashes(k,j,r), ...
                        'VariableNames',{'motion','pairs','parents','rmse200','median200', ...
                        'p95','worst','contrast200','wins_vs_base','change_vs_base','full_forecast_sha256'})];
                end
            end
        end
    end
    detail=vertcat(parts{:});
    outcomes=vertcat(totals{:});
    assert(height(detail)==3840 && height(outcomes)==60);
    writetable(detail,fullfile(root,'results','current_features_pairs.csv'));
    writetable(outcomes,fullfile(root,'results','current_features.csv'));
    fprintf('AS-009I: 768 training traces. 384 validation traces shared between profiles.\n');
    disp(outcomes(outcomes.motion=="all",["profile","target","features","rmse200", ...
        "p95","contrast200","wins_vs_base"]));
end

function [f,ori,plan]=features(history,reference,methods)
    % Exactly the past 50 received rows, excluding temperature and absolute
    % source stamps. The only future data supplied are preset requests.
    d=struct('past',history(end-49:end,1:5,:),'plan',reference);
    [~,ordinary,ori,plan]=ascope.forecast_inputs(d,50);
    n=size(plan,2);
    assert(isequal(size(ordinary),[37 n]) && isequal(plan(:,1:2:end),plan(:,2:2:end)));
    assert(isequal(ori(1:2:end),ori(2:2:end)));
    current=double(reshape(history(end-49:end,6,:),50,n));
    f=cell(size(methods));
    for j=1:numel(methods)
        f{j}=currentDescriptors(ordinary,current,ori,methods(j));
        % Replace forbidden current samples by NaN to check each ablation.
        masked=current;
        switch methods(j)
            case "base"
                masked(:)=NaN;
            case "last"
                masked(1:49,:)=NaN;
            case "lag5"
                masked(46:50,:)=NaN;
            case "recent45"
                masked(1:5,:)=NaN;
        end
        assert(all(isfinite(f{j}),'all') && ...
            isequal(f{j},currentDescriptors(ordinary,masked,ori,methods(j))));
    end
    assert(isequal(cellfun(@(x) size(x,1),f),[37 45 38 45 45]));
end

function f=currentDescriptors(base,current,ori,mode)
    % current: exactly 50 previously delivered samples. No future values.
    if mode=="base"
        f=base;
        return
    end
    switch mode
        case "last"
            f=[base;current(end,:).*ori];
            return
        case "full"
            rows=1:50;
        case "recent45"
            rows=6:50;
        case "lag5"
            rows=1:45;
        otherwise
            error('Unknown current feature group.');
    end
    i=current(rows,:).*ori;
    m=size(i,1);
    extra=[i(end,:);mean(i(end-4:end,:),1);mean(i(end-14:end,:),1); ...
        mean(i,1);mean(i.^2,1);mean(i.*linspace(-1,1,m)',1)];
    for ticks=[4 16]
        w=exp((1-m:0)/ticks);
        extra=[extra;w*i/sum(w)]; %#ok<AGROW>
    end
    f=[base;extra];
end

function model=fitResidual(f,y)
    % AS-008R. No kernel tuning or model selection from validation scores.
    model.center=mean(f,2);
    model.scale=max(std(f,0,2),1e-6);
    z=(f-model.center)./model.scale;
    model.z=z;
    model.base=mean(y,2);
    n=size(z,2);
    model.ridge=((y-model.base)/(z'*z+eye(n)))*z';
    residual=y-(model.base+model.ridge*z);
    model.weight=residual/(gaussian(z,z)+0.01*eye(n));
    assert(all(isfinite(model.weight),'all'));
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
