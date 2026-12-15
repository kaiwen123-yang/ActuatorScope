% Development scoring only. This script loads no formal test data.
scoreDevelopment(fileparts(fileparts(mfilename('fullpath'))));

function scoreDevelopment(root)
    cache=fullfile(root,'local','forecast_v2');
    domains=["v1","ideal","sampled"];
    meta=readtable(fullfile(root,'results','jitter_manifest.csv'),'TextType','string');
    meta=meta(meta.split=="val" & meta.source=="ideal",:);
    for dom=domains
        [input.(dom),q.(dom)]=ascope.development_windows(root,dom,"val");
        if dom=="v1"
            v=input.(dom).past;
            strength.(dom)=double(abs(squeeze(v(33,1,1:2:end))-squeeze(v(1,1,1:2:end)))>.2);
            order.(dom)=-ones(16,1);
        else
            assert(isequal(meta.pair_id(1:2:end),input.(dom).pair));
            strength.(dom)=double(meta.strong(1:2:end));
            order.(dom)=double(meta.order_only(1:2:end));
        end
    end
    detail=cell(192,1);
    records=cell(192,1);
    job=0;
    for train=["ideal","sampled"]
        for h=[10 50]
            for arch=["Direct","Linear","Features","Kernel","MLP","GRU","TCN","Attn"]
                neural=ismember(arch,["MLP","GRU","TCN","Attn"]);
                seeds=0;
                if neural
                    seeds=5101:5103;
                end
                for seed=seeds
                    path=fullfile(cache,arch+"_"+train+"_h"+h+"_s"+seed+".mat");
                    frozen=load(path,'outputs','info','seed','kind','trainDomain','h');
                    assert(frozen.kind==arch && frozen.seed==seed && frozen.trainDomain==train && frozen.h==h);
                    for dom=domains
                        job=job+1;
                        y=frozen.outputs.(dom);
                        target=q.(dom);
                        tag=input.(dom).pair;
                        n=numel(tag);
                        assert(isequal(size(y),size(target)) && all(isfinite(y),'all'));
                        [s,f,orientation,ref]=ascope.forecast_inputs(input.(dom),h);
                        if arch=="Direct"
                            same=true(n,1); % The two reference vectors coincide.
                        elseif ismember(arch,["Kernel","Features"])
                            same=all(f(:,1:2:end)==f(:,2:2:end),1)';
                        else
                            same=squeeze(all(s(:,:,1:2:end)==s(:,:,2:2:end),[1 2]));
                        end
                        assert(isequal(orientation(1:2:end),orientation(2:2:end)));
                        delta=y(:,1:2:end)-y(:,2:2:end);
                        realDelta=target(:,1:2:end)-target(:,2:2:end);
                        assert(isempty(delta(:,same)) || max(abs(delta(:,same)),[],'all')<1e-6);
                        assert(isequal(ref(:,1:2:end),ref(:,2:2:end)));
                        err=y-target;
                        value=zeros(n,4);
                        times=[20 50 100 200];
                        for u=1:4
                            perTrace=sqrt(mean(err(1:times(u),:).^2,1));
                            value(:,u)=mean(reshape(perTrace,2,n),1)';
                        end
                        contrast=sqrt(mean((delta-realDelta).^2,1))';
                        perJob=[value contrast];
                        keys=table(train,dom,arch,h,seed,'VariableNames', ...
                            {'training_source','domain','model','history','seed'});
                        metricNames={'rmse20','rmse50','rmse100','rmse200','contrast200'};
                        rows=[keys(ones(n,1),:) table(tag,strength.(dom),order.(dom),same, ...
                            'VariableNames',{'pair_id','strong','order_only','same_features'}) ...
                            array2table(perJob,'VariableNames',metricNames)];
                        detail{job}=rows;
                        worst=max(value(:,4));
                        tail=sort(value(:,4));
                        p95=tail(ceil(.95*n));
                        stats=table(n,frozen.info.updates,frozen.info.params,p95,worst, ...
                            mean(value(rows.strong==1,4)),mean(value(rows.strong==0,4)), ...
                            'VariableNames',{'pairs','steps','coefficients','p95','worst','strong200','weak200'});
                        records{job}=[keys stats array2table(mean(perJob,1),'VariableNames',metricNames)];
                    end
                end
            end
        end
    end
    assert(job==192);
    summary=vertcat(records{:});
    allPairs=vertcat(detail{:});
    assert(height(allPairs)==64*(16+96+96));
    writetable(summary,fullfile(root,'results','forecast_runs.csv'));
    writetable(allPairs,fullfile(root,'results','forecast_pairs.csv'));
    [key,group]=findgroups(summary(:,1:4));
    group.seeds=splitapply(@numel,summary.seed,key);
    for col=["rmse20","rmse50","rmse100","rmse200","contrast200","p95","worst","strong200","weak200"]
        group.(col)=splitapply(@mean,summary.(col),key);
    end
    group.sd200=splitapply(@std,summary.rmse200,key);
    group.sd200(group.seeds==1)=NaN;
    writetable(group,fullfile(root,'results','forecast_models.csv'));
    inspect=group.training_source=="ideal" & group.domain=="sampled";
    disp(group(inspect,["model","history","rmse200","sd200","contrast200","p95"]))
end
