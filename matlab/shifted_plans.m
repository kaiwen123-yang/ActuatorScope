% AS-009S. New command shapes on existing c3 development histories only.
% Run from the project root: run('matlab/shifted_plans.m')
generateShifted(fileparts(fileparts(mfilename('fullpath'))));

function generateShifted(root)
    [u,m]=ascope.replay_inputs(root,"val");
    n=height(m);
    assert(n==384 && numel(unique(m.parent_id))==96);
    dest=fullfile(root,'local','branches');
    original=load(fullfile(dest,'val.mat'),'q','plan');
    known=readtable(fullfile(root,'results','branch_manifest.csv'),'TextType','string');
    known=known(known.split=="val",:);
    assert(isequal(known.index,(1:9)') && known.branch(1)=="original");
    assert(isequal(ascope.wavehash(original.plan),known.plan_sha256));
    assert(isequal(ascope.wavehash(original.q),known.q_sha256));
    p=ascope.parameters(); p.sub=16; p.inner=struct('hz',m.hz);
    assert(p.delay==1 && p.Ts==.001);
    % The three columns give the onset after the cut, pulse duration (ms),
    % and positive peak (rad). Each setting is followed by its negation.
    settings=[50 100 .025; 25 40 .025; 50 100 .050; 120 60 .025];
    names=["original","mid+","mid-","short+","short-","large+","large-","late+","late-"];
    plan=zeros(200,n,9,'single'); q=plan;
    rows=cell(9,1);
    for k=1:9
        c=u;
        if k==1
            start=0; width=0; peak=0; b=200;
        else
            spec=settings(floor(k/2),:);
            start=spec(1); width=spec(2); peak=(-1)^k*spec(3);
            pulse=peak*sin(pi*(0:width)'/width).^2;
            pulse([1 end])=0;
            range=601+start+(0:width);
            c(range,:)=c(range,:)+pulse;
            b=start+1;
            assert(isequal(c(1:600+b,:),u(1:600+b,:)));
            assert(all(c(601+b,:)~=u(601+b,:)));
            assert(isequal(c(range(end):end,:),u(range(end):end,:)));
        end
        plan(:,:,k)=single(c(601:800,:));
        assert(isequal(plan(:,1:2:end,k),plan(:,2:2:end,k)));
        if k>1
            assert(all(plan(b+1,:,k)~=plan(b+1,:,1)));
            for j=1:9
                assert(all(any(plan(:,:,k)~=original.plan(:,:,j),1)));
            end
        end
        y=ascope.current_loop(p,c,m.ratio,m.q0);
        angle=y.q(602:801,:);
        q(:,:,k)=single(angle);
        if k==1
            reference=angle;
            assert(isequal(plan(:,:,1),original.plan(:,:,1)) && isequal(q(:,:,1),original.q(:,:,1)));
            full=single(permute(cat(3,angle,y.w(602:801,:),y.tau(602:801,:)),[1 3 2]));
            assert(isequal(ascope.wavehash(full),m.truth_sha256));
        end
        unchanged=min(200,b+1);
        assert(isequal(angle(1:unchanged,:),reference(1:unchanged,:)));
        changed=nnz(any(q(:,:,k)~=q(:,:,1),1));
        assert(changed==n*(k>1));
        rows{k}=table("val",k,names(k),start,width,peak,n/4,n,b,unchanged,changed, ...
            ascope.wavehash(plan(:,:,k)),ascope.wavehash(q(:,:,k)), ...
            'VariableNames',{'split','index','branch','start_ms','duration_ms','amplitude_rad', ...
            'parents','traces','shared_ms','unchanged_ms','changed_q_traces','plan_sha256','q_sha256'});
        fprintf('%s: %d shared response ticks, %d changed traces.\n',names(k),unchanged,changed);
    end
    report=vertcat(rows{:});
    assert(numel(unique(report.plan_sha256))==9 && sum(report.changed_q_traces)==3072);
    saved=fullfile(dest,'shifted.mat');
    if ~isfile(saved)
        save(saved,'plan','q','-v7');
    end
    check=load(saved);
    assert(numel(fieldnames(check))==2 && isequal(check.plan,plan) && isequal(check.q,q));
    writetable(report,fullfile(root,'results','shifted_manifest.csv'));
    fprintf('AS-009S source PASS. %d responses on %d existing histories.\n',sum(report.traces),n);
end
