% AS-009P. No training. Only v3 development histories and frozen predictions.
% Each virtual branch gets exactly the same past and a different command suffix.
auditPrefixes(fileparts(fileparts(mfilename('fullpath'))));

function auditPrefixes(root)
    folder=fullfile(root,'data','raw','continuous_v3','val');
    data=load(fullfile(folder,'signals.mat'));
    assert(isequal(size(data.plan),[200 384]));
    models=fullfile(root,'local','ms_v3');
    [commands,meta]=ascope.replay_inputs(root);
    assert(isequal(data.plan,single(commands(601:800,:))));
    assert(isequal(reshape(data.past(:,1,:),200,384),single(commands(401:600,:))));
    % Intrinsic one-tick command delay, states logged before applying commands.
    p=ascope.parameters(); p.sub=16; p.inner=struct('hz',meta.hz);
    assert(p.delay==1);
    ref=simulate(p,commands,meta);
    Z=load(fullfile(folder,'truth.mat'),'truth');
    assert(isequal(single(ref),Z.truth(:,[1 3],:)),'Source replay failed.');
    interventions=["hold40","hold100","hold160","last_only"];
    ticks=[40 100 160 199];
    s=cell(192,1); j=0; examples=cell(4,1);
    for b=1:numel(ticks)
        n=ticks(b);
        u=commands;
        if b<4
            u(601+n:801,:)=repmat(u(600+n,:),201-n,1);
        else
            u(800,:)=u(800,:)+.01;
        end
        plan=single(u(601:800,:));
        assert(isequal(plan(1:n,:),data.plan(1:n,:)));
        assert(all(any(plan(n+1:end,:)~=data.plan(n+1:end,:),1)));
        physical=simulate(p,u,meta);
        assert(isequal(physical(1:n+1,:,:),ref(1:n+1,:,:)), ...
            'A target state changed before the delayed command could take effect.');
        if b<4
            assert(all(any(physical(n+2:end,1,:)~=ref(n+2:end,1,:),1),'all'));
        end
        signals={data.past,data.stress};
        labels=["nominal","stress"];
        for H=[50 200]
            for readI=[0 1]
                for seed=9201:9203
                    f=load(fullfile(models,"ms_"+H+"_"+readI+"_"+seed+".mat"), ...
                        'net','pred','history','withCurrent','seed');
                    assert(f.history==H && f.withCurrent==readI && f.seed==seed);
                    for k=1:2
                        hist=signals{k};
                        original=predictOnly(f.net,hist,data.plan,H,readI);
                        cached=f.pred(:,:,:,k);
                        assert(max(abs(original-cached),[],'all')<1e-6);
                        if b==1
                            copy=predictOnly(f.net,hist,data.plan,H,readI);
                            assert(isequal(original,copy),'Same-query replay changed.');
                        end
                        revised=predictOnly(f.net,hist,plan,H,readI);
                        for target=1:2
                            diffPred=double(revised(:,:,target))-double(original(:,:,target));
                            changes=reshape(physical(:,target,:)-ref(:,target,:),200,384);
                            % Use the first n samples for the public comparison;
                            % the source assertion above covers one extra tick.
                            early=sqrt(mean(diffPred(1:n,:).^2,1));
                            later=(n+1):200;
                            effect=sqrt(mean(changes(later,:).^2,1));
                            error=sqrt(mean((diffPred(later,:)-changes(later,:)).^2,1));
                            j=j+1;
                            unit=["q_rad","torque_Nm"];
                            s{j}=table(interventions(b),n,H,readI,seed,labels(k),unit(target), ...
                                mean(early),median(early),max(early),sum(early>1e-6), ...
                                mean(effect),mean(error),max(abs(changes(1:n,:)),[],'all'), ...
                                'VariableNames',{'action','shared_ms','history','current','seed', ...
                                'profile','target','pre_rms_mean','pre_rms_median','pre_rms_max', ...
                                'pre_gt_1e_minus6_n384','post_true_rms','post_effect_error','pre_true_max'});
                            if b==2 && H==200 && readI && k==1 && target==1 && seed==9201
                                sample=table((1:200)',sqrt(mean(diffPred.^2,2)), ...
                                    sqrt(mean(changes.^2,2)),'VariableNames', ...
                                    {'ms','network_change_rms_rad','sim_change_rms_rad'});
                            end
                        end
                    end
                end
            end
        end
        examples{b}=mean(abs(plan-data.plan),2);
    end
    runs=vertcat(s{:});
    assert(height(runs)==192 && all(isfinite(runs.pre_rms_mean)));
    [ix,byModel]=findgroups(runs(:,["action","shared_ms","history","current","profile","target"]));
    for col=["pre_rms_mean","pre_rms_median","pre_rms_max","pre_gt_1e_minus6_n384", ...
            "post_true_rms","post_effect_error","pre_true_max"]
        byModel.(col)=splitapply(@mean,runs.(col),ix);
    end
    sample.plan_abs_change_rad=examples{2};
    out=fullfile(root,'results');
    writetable(runs,fullfile(out,'prefix_runs.csv'));
    writetable(byModel,fullfile(out,'prefix_summary.csv'));
    writetable(sample,fullfile(out,'prefix_curve.csv'));
    disp(byModel(byModel.history==200 & byModel.current==1 & byModel.profile=="nominal",:))
end

function result=simulate(p,c,m)
    y=ascope.current_loop(p,c,m.ratio,m.q0);
    result=permute(cat(3,y.q(602:801,:),y.tau(602:801,:)),[1 3 2]);
end

function result=predictOnly(net,h,plan,H,readI)
    [x,s,r]=ascope.ms_inputs(h,plan,H,readI);
    pred=extractdata(predict(net,dlarray(x,'CTB')));
    result=cat(3,r+.1*s.*pred(1:200,:),s.*pred(201:end,:));
    assert(all(isfinite(result),'all'));
end
