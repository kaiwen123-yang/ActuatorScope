% AS-008R. Exploratory, post-validation control. No formal test access.
checkResidual(fileparts(fileparts(mfilename('fullpath'))));

function checkResidual(root)
    domains=["v1","ideal","sampled"];
    names=["Features","Kernel","Residual"];
    [a,ya]=ascope.development_windows(root,"v1","train");
    predictions=cell(2,3);
    sources=["ideal","sampled"];
    for s=1:2
        [b,yb]=ascope.development_windows(root,sources(s),"train");
        d=struct('past',cat(3,a.past,b.past),'plan',[a.plan b.plan]);
        [~,f,ori,plan]=ascope.forecast_inputs(d,50);
        y=([ya yb]-plan).*ori/.1;
        assert(isequal(size(y),[200 288]) && isequal(size(f),[37 288]));
        center=mean(f,2);
        scale=max(std(f,0,2),1e-6);
        z=(f-center)./scale;
        base=mean(y,2);
        delta=y-base;
        eyeN=eye(size(z,2));
        ridge=(delta/(z'*z+eyeN))*z';
        system=gaussian(z,z)+0.01*eyeN;
        kernel=delta/system;
        % Fixed linear mean. Regress only its in-sample training residual.
        residual=(y-(base+ridge*z))/system;
        for k=1:3
            v=ascope.development_windows(root,domains(k),"val");
            [~,fv,oriV,ref]=ascope.forecast_inputs(v,50);
            zv=(fv-center)./scale;
            cross=gaussian(z,zv);
            linear=base+ridge*zv;
            out=cat(3,linear,base+kernel*cross,linear+residual*cross);
            predictions{s,k}=ref+0.1*oriV.*out;
            assert(all(isfinite(predictions{s,k}),'all'));
        end
    end
    % Only after all 18 sets of predictions are fixed, obtain labels and
    % previously published scores for a numerical replay comparison.
    folder=fullfile(root,'results');
    old=readtable(fullfile(folder,'forecast_pairs.csv'),'TextType','string');
    previous=readtable(fullfile(folder,'forecast_models.csv'),'TextType','string');
    metrics=["rmse20","rmse50","rmse100","rmse200","contrast200"];
    records=cell(18,1);
    groups=cell(18,1);
    at=0;
    maxReplay=0;
    for k=1:3
        [v,target]=ascope.development_windows(root,domains(k),"val");
        n=numel(v.pair);
        assert(n==16+80*(k~=1));
        for s=1:2
            for j=1:3
                at=at+1;
                est=predictions{s,k}(:,:,j);
                assert(isequal(size(est),size(target)));
                err=est-target;
                times=[20 50 100 200];
                scores=zeros(n,5);
                for r=1:4
                    perTrace=sqrt(mean(err(1:times(r),:).^2,1));
                    scores(:,r)=mean(reshape(perTrace,2,n),1)';
                end
                contrast=(est(:,1:2:end)-est(:,2:2:end)) - ...
                    (target(:,1:2:end)-target(:,2:2:end));
                scores(:,5)=sqrt(mean(contrast.^2,1))';
                id=table(sources(s),domains(k),names(j),50,'VariableNames', ...
                    {'training_source','domain','model','history'});
                records{at}=[id(ones(n,1),:) table(v.pair,'VariableNames',{'pair_id'}) ...
                    array2table(scores,'VariableNames',metrics)];
                sorted=sort(scores(:,4));
                p95=sorted(ceil(0.95*n));
                [worst,idx]=max(scores(:,4));
                groups{at}=[id table(n,'VariableNames',{'pairs'}) ...
                    array2table(mean(scores,1),'VariableNames',metrics) ...
                    table(p95,worst,v.pair(idx),'VariableNames',{'p95','worst','worst_pair'})];
                if j<=2
                    select=@(t) t.training_source==sources(s) & t.domain==domains(k) & ...
                        t.model==names(j) & t.history==50;
                    prior=old(select(old),:);
                    assert(isequal(prior.pair_id,v.pair) && all(prior.seed==0));
                    columns=[metrics "p95" "worst"];
                    batch=previous(select(previous),:);
                    assert(height(batch)==1 && batch.seeds==1);
                    maxReplay=max([maxReplay max(abs(prior{:,metrics}-scores),[],'all') ...
                        max(abs(batch{:,columns}-groups{at}{:,columns}))]);
                end
            end
        end
    end
    assert(maxReplay<1e-10,'Baseline metrics differ from forecast_trial.');
    pairs=vertcat(records{:});
    summary=vertcat(groups{:});
    assert(height(pairs)==1248 && height(summary)==18);
    writetable(pairs,fullfile(folder,'kernel_residual_pairs.csv'));
    writetable(summary,fullfile(folder,'kernel_residual.csv'));
    fprintf('AS-008R: 832 baseline pair rows matched. Max metric error %.3g rad.\n',maxReplay);
    disp(summary(:,["training_source","domain","model","rmse200","p95","worst","contrast200","worst_pair"]));
end

function k=gaussian(a,b)
    d2=sum(a.^2,1)'+sum(b.^2,1)-2*(a'*b);
    k=exp(-max(0,d2)/(2*size(a,1)));
end
