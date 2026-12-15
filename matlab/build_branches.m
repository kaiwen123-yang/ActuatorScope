% AS-009B. Development-only branch labels. No future telemetry is an input.
% From the project root: run('matlab/build_branches.m')
buildBranches(fileparts(fileparts(mfilename('fullpath'))));

function buildBranches(root)
    started=tic;
    dest=fullfile(root,'local','branches');
    if ~isfolder(dest), mkdir(dest); end
    branches=["original","early+","early-","late+","late-", ...
        "hold40","hold100","hold160","last_only"];
    % Pulse endpoints are zero. The delayed command changes the first
    % derivative after the shared prefix and one more unchanged sample.
    shared=[200 1 1 101 101 40 100 160 199];
    rows=cell(14,1); row=0;
    for fold=["train","val"]
        [u,m]=ascope.replay_inputs(root,fold);
        n=height(m);
        kmax=5+4*(fold=="val");
        assert(n==384*(1+(fold=="train")) && numel(unique(m.parent_id))==n/4);
        source=fullfile(root,'data','raw','continuous_v3',fold);
        s=load(fullfile(source,'signals.mat'),'past','stress','plan');
        t=load(fullfile(source,'truth.mat'),'truth');
        assert(isequal(ascope.wavehash(s.past),m.past_sha256));
        assert(isequal(ascope.wavehash(s.stress),m.stress_sha256));
        assert(isequal(ascope.wavehash(reshape(s.plan,200,1,n)),m.plan_sha256));
        assert(isequal(ascope.wavehash(t.truth),m.truth_sha256));
        assert(isequal(s.plan,single(u(601:800,:))) && ...
            isequal(reshape(s.past(:,1,:),200,n),reshape(s.stress(:,1,:),200,n), ...
                single(u(401:600,:))));
        if fold=="val"
            costs=readtable(fullfile(root,'results','choice_costs.csv'),'TextType','string');
            assert(isequal(costs.trace,m.trace_id) && isequal(costs.parent,m.parent_id));
            fixed=costs{:,["original","early_plus","early_minus","late_plus","late_minus"]};
        end
        p=ascope.parameters(); p.sub=16; p.inner=struct('hz',m.hz);
        assert(p.delay==1 && p.Ts==.001);
        plan=zeros(200,n,kmax,'single'); q=plan; isense=plan;
        for k=1:kmax
            c=intervene(u,k,shared(k));
            plan(:,:,k)=single(c(601:800,:));
            b=shared(k); unchanged=min(200,b+1);
            assert(isequal(c(1:600+b,:),u(1:600+b,:)));
            if k>1
                assert(all(c(601+b,:)~=u(601+b,:)));
                assert(all(any(plan(b+1:end,:,k)~=s.plan(b+1:end,:),1)));
            end
            assert(isequal(plan(:,1:2:end,k),plan(:,2:2:end,k)));
            y=ascope.current_loop(p,c,m.ratio,m.q0);
            angle=y.q(602:801,:); current=y.iSense(602:801,:);
            if k==1
                refAngle=angle; refCurrent=current;
                original=single(permute(cat(3,angle,y.w(602:801,:),y.tau(602:801,:)),[1 3 2]));
                assert(isequal(original,t.truth) && ...
                    isequal(ascope.wavehash(original),m.truth_sha256),'Original replay mismatch.');
            end
            early=1:unchanged;
            assert(isequal(angle(early,:),refAngle(early,:)) && ...
                isequal(current(early,:),refCurrent(early,:)),'Non-causal source response.');
            q(:,:,k)=single(angle);
            isense(:,:,k)=single(current);
            changed=nnz(any(q(:,:,k)~=q(:,:,1),1));
            assert(changed==n*(unchanged<200),'Unexpected changed-angle count.');
            checked=0; maxError=NaN;
            if fold=="val" && k<=5
                % AS-009Q pairs state at t+1 with original request at t.
                cost=sqrt(mean((angle-u(601:800,:)).^2,1))';
                maxError=max(abs(cost-fixed(:,k)));
                assert(maxError<1e-12,'AS-009Q cost mismatch.');
                checked=n;
            end
            row=row+1;
            rows{row}=table(fold,k,branches(k),n/4,n,b,unchanged,changed,checked,maxError, ...
                ascope.wavehash(plan(:,:,k)),ascope.wavehash(q(:,:,k)),ascope.wavehash(isense(:,:,k)), ...
                'VariableNames',{'split','index','branch','parents','traces','shared_ms', ...
                'unchanged_ms','changed_q_traces','costs_checked','max_cost_delta_rad', ...
                'plan_sha256','q_sha256','isense_sha256'});
            fprintf('%s %s %d traces, %d unchanged ms, %.2f s\n',fold,branches(k),n,unchanged,toc(started));
        end
        path=fullfile(dest,fold+".mat");
        if ~isfile(path)
            save(path,'plan','q','isense','-v7');
        end
        saved=load(path);
        assert(numel(fieldnames(saved))==3 && isequal(saved.plan,plan) && ...
            isequal(saved.q,q) && isequal(saved.isense,isense),'Branch cache mismatch.');
        if fold=="val"
            % Single-precision storage changes the costs slightly. Verify
            % that it preserves the five-way hindsight choice on each trace.
            stored=squeeze(sqrt(mean((double(saved.q(:,:,1:5))-double(saved.plan(:,:,1))).^2,1)));
            [~,bestStored]=min(stored,[],2);
            [~,bestOriginal]=min(fixed,[],2);
            drift=max(abs(stored-fixed),[],'all');
            assert(drift<1e-8 && isequal(bestStored,bestOriginal));
            fprintf('Cache cost drift %.4g rad, %d matching choices.\n',drift,n);
        end
    end
    report=vertcat(rows{:});
    assert(height(report)==14 && sum(report.costs_checked)==1920);
    assert(sum(report.traces)==7296 && sum(report.changed_q_traces)==5760);
    writetable(report,fullfile(root,'results','branch_manifest.csv'));
    fprintf('AS-009B PASS. %d plan responses, maximum AS-009Q cost difference %.4g rad.\n', ...
        sum(report.traces),max(report.max_cost_delta_rad,[],'omitnan'));
end

function c=intervene(u,k,b)
    c=u;
    if k>=2 && k<=5
        bump=.025*sin(pi*(0:100)'/100).^2; bump([1 end])=0;
        rows=(601:701)+100*(k>=4);
        c(rows,:)=c(rows,:)+(-1)^k*bump;
    elseif k>=6 && k<=8
        c(601+b:801,:)=repmat(u(600+b,:),201-b,1);
    elseif k==9
        c(800,:)=u(800,:)+.01;
    end
end
