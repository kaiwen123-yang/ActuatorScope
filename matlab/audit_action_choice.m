% AS-009Q. Five simulated commands; no tuning, training, or hardware.
actionAudit(fileparts(fileparts(mfilename('fullpath'))));
function actionAudit(root)
    [c,m]=ascope.replay_inputs(root);
    data=load(fullfile(root,'data','raw','continuous_v3','val','signals.mat'),'past','plan');
    p=ascope.parameters(); p.sub=16; p.inner=struct('hz',m.hz);
    n=height(m); assert(n==384);
    objective=c(601:800,:);
    assert(isequal(single(objective),data.plan));
    a=1:2:n; b=a+1;
    assert(isequal(data.plan(:,a),data.plan(:,b)));
    matched=squeeze(all(data.past(191:200,1:5,a)==data.past(191:200,1:5,b),[1 2]));
    plusI=squeeze(all(data.past(191:200,1:7,a)==data.past(191:200,1:7,b),[1 2]));
    bump=.025*sin(pi*(0:100)'/100).^2; bump([1 end])=0;
    menu=zeros(201,5);
    menu(1:101,2:3)=[bump -bump];
    menu(101:201,4:5)=[bump -bump];
    % Use all 12 frozen v3 predictors. Do not condition forecasts on labels.
    records=cell(12,1); choices=zeros(n,12); at=0;
    for H=[50 200]
        for readI=[0 1]
            for seed=9201:9203
                at=at+1;
                f=load(fullfile(root,'local','ms_v3',"ms_"+H+"_"+readI+"_"+seed+".mat"),'net');
                cost=zeros(n,5);
                for j=1:5
                    plan=single(objective+menu(1:200,j));
                    [x,s,r]=ascope.ms_inputs(data.past,plan,H,readI);
                    z=extractdata(predict(f.net,dlarray(x,'CTB')));
                    q=double(r+.1*s.*z(1:200,:));
                    cost(:,j)=sqrt(mean((q-objective).^2,1))';
                end
                [~,choices(:,at)]=min(cost,[],2);
                records{at}=table(H,readI,seed,'VariableNames',{'history','current','seed'});
            end
        end
    end
    % Generate target trajectories after all choices are made.
    truth=zeros(n,5);
    for j=1:5
        u=c; u(601:801,:)=u(601:801,:)+menu(:,j);
        y=ascope.current_loop(p,u,m.ratio,m.q0);
        q=y.q(602:801,:);
        if j==1
            nominal=q;
        elseif j>=4
            assert(isequal(q(1:101,:),nominal(1:101,:)));
        end
        truth(:,j)=sqrt(mean((q-objective).^2,1))';
    end
    [opt,rank]=min(truth,[],2);
    gap=truth-opt;
    common=min((gap(a,:)+gap(b,:))/2,[],2);
    assert(min(common)>-1e-12);
    bits=common>1e-10;
    pair=table(m.pair_id(a),m.parent_id(a),m.moving(a),matched,plusI,rank(a),rank(b), ...
        common,bits,'VariableNames',{'pair','parent','moving','same10','same10_i', ...
        'bestA','bestB','shared_choice_gap_rad','conflict'});
    selection=vertcat(records{:});
    scores=zeros(at,4);
    for j=1:at
        regret=gap(sub2ind([n 5],(1:n)',choices(:,j)));
        scores(j,:)=[mean(regret),mean(regret<truth(:,1)-opt-1e-10), ...
            mean(regret>truth(:,1)-opt+1e-10),nnz(regret<1e-10)];
    end
    selection=[selection array2table(scores,'VariableNames', ...
        {'mean_regret_rad','better_than_original','worse_than_original','near_min_count'})];
    out=fullfile(root,'results');
    cost=table(m.trace_id,m.parent_id,'VariableNames',{'trace','parent'});
    cost=[cost array2table(truth,'VariableNames',{'original','early_plus','early_minus','late_plus','late_minus'})];
    for j=1:at
        cost.("choice_"+selection.history(j)+"_"+selection.current(j)+"_"+selection.seed(j))=choices(:,j);
    end
    assert(all(isfinite(truth),'all'));
    writetable(cost,fullfile(out,'choice_costs.csv'));
    writetable(pair,fullfile(out,'choice_pairs.csv'));
    writetable(selection,fullfile(out,'choice_models.csv'));
    fprintf('Costs of five fixed actions, rad: '); disp(mean(truth,1));
    fprintf('Best in hindsight %.8g. Mean regrets for fixed actions: ',mean(opt)); disp(mean(gap,1));
    for valid={true(192,1),matched,plusI}
        mask=valid{1};
        fprintf('Pairs %d conflicts %d, mean shared gap %.7g rad max %.7g rad.\n', ...
            nnz(mask),nnz(bits & mask),mean(common(mask)),max(common(mask)));
    end
    disp(selection)
end
