% Frozen output evaluation. Only the continuous_v3 development validation fold.
summarizeMS(fileparts(fileparts(mfilename('fullpath'))));

function summarizeMS(root)
    folder=fullfile(root,'local','ms_v3');
    runs=cell(12,1); estimates=cell(12,1);
    n=0;
    for seed=9201:9203
        for h=[50 200]
            for i=0:1
                n=n+1;
                a=load(fullfile(folder,"ms_"+h+"_"+i+"_"+seed+".mat"), ...
                    'seed','history','withCurrent','updates','params','pred');
                assert(a.seed==seed && a.history==h && a.withCurrent==i);
                assert(a.updates==384 && a.params==37104 && isequal(size(a.pred),[200 384 2 2]));
                assert(all(isfinite(a.pred),'all'));
                estimates{n}=double(a.pred);
                runs{n}=table(seed,h,i,a.updates,a.params,'VariableNames', ...
                    {'seed','history','current','updates','parameters'});
            end
        end
    end
    key=vertcat(runs{:});
    data=load(fullfile(root,'data','raw','continuous_v3','val','truth.mat'));
    m=data.meta;
    odd=1:2:384; even=2:2:384;
    assert(isequal(m.parent_id(odd),m.parent_id(even)) && ...
        isequal(m.parent_id(1:192),m.parent_id(193:end)) && nnz(m.moving)==192);
    actual=double(permute(data.truth(:,[1,3],:),[1 3 2]));
    records=cell(48,1); summary=cell(144,1); q=0; z=0;
    profiles=["nominal","stress"]; targets=["angle_rad","torque_Nm"];
    for j=1:height(key)
        for view=1:2
            for k=1:2
                e=estimates{j}(:,:,k,view)-actual(:,:,k);
                score=sqrt(mean(e.^2,1));
                paired=(score(odd)+score(even))'/2;
                gap=sqrt(mean((e(:,odd)-e(:,even)).^2,1))';
                id=[key(j,:) table(profiles(view),targets(k),'VariableNames',{'profile','target'})];
                z=z+1;
                vals=table(paired,gap,'VariableNames',{'rmse200','contrast200'});
                records{z}=[id(ones(192,1),:) m(odd,["pair_id","parent_id","moving"]) vals];
                for mode=["all","rest","moving"]
                    select=mode=="all" | m.moving(odd)==(mode=="moving");
                    v=sort(paired(select)); count=numel(v);
                    q=q+1;
                    summary{q}=[id table(mode,count,mean(v),median(v),v(ceil(.95*count)), ...
                        v(end),mean(gap(select)),'VariableNames', ...
                        {'motion','pairs','rmse200','median200','p95','worst','contrast200'})];
                end
            end
        end
    end
    detail=vertcat(records{:});
    trial=vertcat(summary{:});
    [idx,models]=findgroups(trial(:,["history","current","profile","target","motion","pairs"]));
    for name=["rmse200","median200","p95","worst","contrast200"]
        models.(name)=splitapply(@mean,trial.(name),idx);
    end
    models.sd=splitapply(@std,trial.rmse200,idx);
    assert(height(trial)==144 && height(detail)==9216 && height(models)==48);
    out=fullfile(root,'results');
    writetable(trial,fullfile(out,'multiscale_runs.csv'));
    writetable(detail,fullfile(out,'multiscale_pairs.csv'));
    writetable(models,fullfile(out,'multiscale_models.csv'));
    disp(models(models.motion=="all",["history","current","profile","target","rmse200","p95","sd"]));
end
