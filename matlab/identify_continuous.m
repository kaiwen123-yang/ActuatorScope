% AS-009C. Development-only static-reset estimator, CPU. From repo root:
% run('matlab/identify_continuous.m')
identifyContinuous(fileparts(fileparts(mfilename('fullpath'))));

function identifyContinuous(root)
    start=tic;
    folder=fullfile(root,'data','raw','continuous_v3','val');
    x=load(fullfile(folder,'signals.mat'),'past','plan','stress');
    assert(isequal(size(x.past),size(x.stress),[200 8 384]));
    assert(isequal(size(x.plan),[200 384]));
    % Restrict inputs before any fitting. No absolute time, source IDs,
    % velocities, initial state, categories or unobservable channels.
    history=cat(4,x.past(151:200,[1 2 4 6],:),x.stress(151:200,[1 2 4 6],:));
    assert(isequal(history(:,1,:,1),history(:,1,:,2)));
    command=double(squeeze(history(:,1,:,1)));
    plan=double(x.plan);
    assert(all(isfinite(history),'all') && all(isfinite(plan),'all'));
    prior=readtable(fullfile(root,'results','graybox_v1_frozen.csv'),'TextType','string');
    fit=prior(prior.model=="backcalc" & prior.selected==1,:);
    assert(height(fit)==1);
    p=ascope.parameters();
    p.controller=fit.model; p.aw=fit.beta_per_s; p.delay=fit.delay_ticks; p.sub=16;
    assert(p.Ts==0.001 && p.delay==1);
    % Forward simulations accept the planned command but their strictly
    % historical columns are the only ones passed to the fit.
    requests=[command;plan;plan(end,:)];
    [bank,paths,params]=makeBank(p,requests);
    fprintf('Catalogue %.2f s\n',toc(start));
    frozen=cell(2,2);
    for noise=1:2
        for enhanced=1:2
            channels=2:(3+double(enhanced==2));
            visible=double(history(:,channels,:,noise));
            frozen{noise,enhanced}=estimate(p,bank,paths,params,visible,requests);
            fprintf('Observation %d, features %d frozen %.2f s\n',noise,enhanced,toc(start));
        end
    end
    % Only this scorer can read the target file.
    scoreContinuous(root,folder,frozen);
    fprintf('Elapsed %.2f s.\n',toc(start));
end

function [bank,paths,params]=makeBank(p,u)
    % Columns 1:25 are sampled PI at 5 x 5 nodes. 26:29 reproduce the
    % original ideal/sampled x low/medium inertia catalogue.
    [r,f]=ndgrid(0.5:0.125:1,130:40:290);
    params=[r(:) f(:);0.5 NaN;1 NaN;0.5 200;1 200];
    n=size(u,2);
    bank=zeros(50,n,29,2);
    paths=zeros(200,n,29,2);
    for block=1:7
        if block<=5
            cols=5*(block-1)+(1:5);
        else
            cols=26+2*(block-6)+(0:1);
        end
        m=numel(cols);
        v=repmat(u,1,m);
        inertia=repelem(params(cols,1)',n);
        if block==6
            ideal=p; ideal.sub=8;
            y=ascope.rollout(ideal,v,inertia,v(1,:));
            current=y.i;
        else
            p.inner=struct('hz',params(cols(1),2));
            y=ascope.current_loop(p,v,inertia,v(1,:));
            current=y.iSense;
        end
        bank(:,:,cols,1)=reshape(y.a(1:50,:),50,n,m);
        bank(:,:,cols,2)=reshape(current(1:50,:),50,n,m);
        paths(:,:,cols,1)=reshape(y.q(52:251,:),200,n,m);
        paths(:,:,cols,2)=reshape(y.tau(52:251,:),200,n,m);
    end
    % No known future command may influence the historical simulation.
    r=[1 12 25];
    probe=u(1:50,1:3);
    p.inner.hz=params(r,2)';
    y=ascope.current_loop(p,probe,params(r,1)',probe(1,:));
    for k=1:3
        assert(max(abs(y.a(:,k)-bank(:,k,r(k),1)))<1e-12);
        assert(max(abs(y.iSense(:,k)-bank(:,k,r(k),2)))<1e-12);
    end
end

function output=estimate(p,bank,paths,params,visible,u)
    [loss,last,count]=historyLoss(bank,visible);
    [~,four]=min(sum(loss(:,:,26:29).^2,1),[],3);
    [~,recent]=min(sum(last.^2,1),[],3);
    [~,grid]=min(sum(loss(:,:,1:25).^2,1),[],3);
    [corners,weights,fitError]=triangleFit(loss(:,:,1:25));
    bestGrid=min(sum(loss(:,:,1:25).^2,1),[],3);
    assert(all(fitError<=bestGrid+1e-6*(1+bestGrid)));
    % First three methods use one vertex. The fourth and fifth share an
    % inferred parameter pair, but propagate it in different ways.
    methods=["original4","latest25","grid25","interpolated","continuous","refined"];
    n=size(u,2);
    pred=zeros(200,n,2,numel(methods));
    estimates=zeros(n,2,numel(methods));
    index={25+four,recent,grid,corners};
    for m=1:4
        points=index{m};
        w=ones(1,n);
        if m==4
            w=weights;
        end
        for j=1:size(points,1)
            vertex=points(j,:);
            linear=(1:n)+(vertex-1)*n;
            for k=1:2
                field=reshape(paths(:,:,:,k),200,[]);
                pred(:,:,k,m)=pred(:,:,k,m)+field(:,linear).*w(j,:);
            end
            estimates(:,:,m)=estimates(:,:,m)+params(vertex,:).*w(j,:)';
        end
    end
    estimates(:,:,5)=estimates(:,:,4);
    p.inner=struct('hz',estimates(:,2,5)');
    y=ascope.current_loop(p,u,estimates(:,1,5)',u(1,:));
    pred(:,:,:,5)=cat(3,y.q(52:end,:),y.tau(52:end,:));
    % Exploratory correction, added after inspecting the five baselines.
    % Only the pre-cut part of each simulation determines step acceptance.
    [theta,diagnostic]=polish(p,u(1:50,:),visible,estimates(:,:,5));
    estimates(:,:,6)=theta;
    p.inner.hz=theta(:,2)';
    y=ascope.current_loop(p,u,theta(:,1)',u(1,:));
    pred(:,:,:,6)=cat(3,y.q(52:end,:),y.tau(52:end,:));
    assert(all(isfinite(pred),'all') && all(isfinite(estimates(:,1,:)),'all'));
    assert(all(isfinite(estimates(:,2,2:end)),'all'));
    output=struct('methods',methods,'estimates',estimates,'pred',pred, ...
        'fresh',count','diagnostic',diagnostic);
end

function [loss,last,count]=historyLoss(bank,h)
    n=size(h,3);
    width=size(bank,3);
    age=reshape(h(:,2,:),50,n)*1000;
    assert(all(abs(age-round(age))<1e-4 & age>=0,'all'));
    src=(1:50)'-round(age);
    assert(all(diff(src,1,1)>=0,'all'));
    valid=src>=1 & [true(1,n);diff(src,1,1)>0];
    count=sum(valid,1);
    assert(all(count>0));
    ix=max(src,1)+50*(0:n-1)+50*n*reshape(0:width-1,1,1,[]);
    endpoint=max(valid.*(1:50)',[],1)+50*(0:n-1)+50*n*reshape(0:min(25,width)-1,1,1,[]);
    loss=[]; last=[];
    % Frozen nominal sensor floor, identical weights for both noise modes.
    scale=sqrt(([0.25 5]*1e-4).^2+[1e-4 0.01].^2/12);
    for k=1:size(h,2)-1
        z=bank(:,:,:,k);
        reading=reshape(h(:,2*k-1,:),50,n);
        e=(z(ix)-reading).*valid/scale(k);
        loss=[loss;e]; %#ok<AGROW>
        last=[last;e(endpoint)]; %#ok<AGROW>
    end
end

function [theta,diagnostic]=polish(p,u,visible,theta)
    % Two damped finite-difference Gauss-Newton updates in grid coordinates.
    % Bound steps to half a cell. Reject any trial without strict reduction.
    scale=[0.125 40];
    lo=[0.5 130]; hi=[1 290];
    n=size(u,2);
    width=0.002;
    diagnostic=zeros(n,4);
    for step=1:2
        h=width*(1-2*(theta>(lo+hi)/2));
        probe=[theta;theta+[scale(1)*h(:,1) zeros(n,1)]; ...
            theta+[zeros(n,1) scale(2)*h(:,2)]];
        residual=localError(p,u,visible,probe);
        r=residual(:,:,1);
        v=(residual(:,:,2)-r)./h(:,1)';
        w=(residual(:,:,3)-r)./h(:,2)';
        vv=1.001*sum(v.^2,1)+1e-6;
        ww=1.001*sum(w.^2,1)+1e-6;
        vw=sum(v.*w,1);
        vr=sum(v.*r,1); wr=sum(w.*r,1);
        denom=vv.*ww-vw.^2;
        delta=[(vw.*wr-ww.*vr)./denom; (vw.*vr-vv.*wr)./denom]';
        trial=max(lo,min(hi,theta+scale.*max(-0.5,min(0.5,delta))));
        old=sum(r.^2,1)';
        new=sum(localError(p,u,visible,trial).^2,1)';
        assert(all(isfinite(old) & isfinite(new)));
        accept=new<old;
        theta(accept,:)=trial(accept,:);
        diagnostic(:,step)=accept;
        if step==1
            diagnostic(:,3)=old;
        end
        diagnostic(:,4)=min(old,new);
    end
    assert(all(diagnostic(:,4)<=diagnostic(:,3)+1e-8));
end

function r=localError(p,u,visible,theta)
    assert(size(u,1)==50);
    n=size(u,2);
    width=size(theta,1)/n;
    cmd=repmat(u,1,width);
    p.inner.hz=theta(:,2)';
    y=ascope.current_loop(p,cmd,theta(:,1)',cmd(1,:));
    bank=cat(4,reshape(y.a,50,n,width),reshape(y.iSense,50,n,width));
    r=historyLoss(bank,visible);
end

function [corners,w,best]=triangleFit(e)
    % Exact least-squares projection onto each affine triangle in the
    % residual space. A singular triangle has a minimizer on an edge.
    n=size(e,2);
    best=inf(1,n); corners=zeros(3,n); w=zeros(3,n);
    for j=0:3
        for i=1:4
            base=i+5*j;
            for vertices=base+[0 0;1 5;6 6]
                a=e(:,:,vertices(1));
                b=e(:,:,vertices(2))-a;
                c=e(:,:,vertices(3))-a;
                bb=sum(b.^2,1); cc=sum(c.^2,1); bc=sum(b.*c,1);
                ab=sum(a.*b,1); ac=sum(a.*c,1);
                det=bb.*cc-bc.^2;
                interior=det>1e-12*bb.*cc;
                det(~interior)=1;
                x=(bc.*ac-cc.*ab)./det;
                y=(bc.*ab-bb.*ac)./det;
                feasible=interior & x>=0 & y>=0 & x+y<=1;
                x(~feasible)=0; y(~feasible)=0;
                update(x,y);
                zero=zeros(1,n);
                update(clip(-ab,bb),zero);
                update(zero,clip(-ac,cc));
                fraction=clip(sum((a+b).*(b-c),1),sum((b-c).^2,1));
                update(1-fraction,fraction);
            end
        end
    end
    assert(all(corners(:)>0) && min(w,[],'all')>=-1e-12);
    assert(max(abs(sum(w,1)-1))<1e-12);
    function update(u,v)
        score=sum((a+b.*u+c.*v).^2,1);
        keep=score<best;
        best(keep)=score(keep);
        corners(:,keep)=repmat(vertices,1,nnz(keep));
        w(:,keep)=[1-u(keep)-v(keep);u(keep);v(keep)];
    end
end

function v=clip(a,b)
    v=max(0,min(1,a./max(b,realmin)));
end

function scoreContinuous(root,folder,frozen)
    z=load(fullfile(folder,'truth.mat'),'meta','truth');
    meta=z.meta;
    assert(isequal(size(z.truth),[200 3 384]) && height(meta)==384);
    assert(all(meta.split=="val") && isequal(meta.local_column,(1:384)'));
    assert(isequal(ascope.wavehash(z.truth),meta.truth_sha256));
    assert(numel(unique(meta.parent_id))==96 && numel(unique(meta.pair_id))==192);
    labels=permute(double(z.truth(:,[1 3],:)),[1 3 2]);
    assert(all(isfinite(labels),'all'));
    assert(isequal(logical(meta.moving),[false(192,1);true(192,1)]));
    paired={'pair_id','parent_id','moving','ratio','hz','strong','order_only'};
    assert(isequal(meta(1:2:end,paired),meta(2:2:end,paired)));
    modes=["nominal" "stress"];
    features=["angle" "angle_current"];
    groups=["overall" "strong" "weak"];
    segments=["rest" "moving"];
    traceTables={}; pairTables={}; summaries={}; checks={};
    for noise=1:2
        for enhanced=1:2
            fit=frozen{noise,enhanced};
            checks{end+1}=[table(meta.trace_id,meta.moving, ...
                repmat(modes(noise),384,1),repmat(features(enhanced),384,1), ...
                'VariableNames',{'trace_id','moving','mode','channels'}), ...
                array2table(fit.diagnostic,'VariableNames', ...
                {'accept1','accept2','before_sse','after_sse'})]; %#ok<AGROW>
            for k=1:numel(fit.methods)
                model=fit.methods(k);
                err=squeeze(sqrt(mean((fit.pred(:,:,:,k)-labels).^2,1)));
                a=meta(:,[{'trace_id'} paired]);
                a.mode=repmat(modes(noise),384,1);
                a.channels=repmat(features(enhanced),384,1);
                a.method=repmat(model,384,1);
                a.fresh=fit.fresh;
                a.ratio_hat=fit.estimates(:,1,k);
                a.hz_hat=fit.estimates(:,2,k);
                a.q_rmse_rad=err(:,1);
                a.tau_rmse_Nm=err(:,2);
                traceTables{end+1}=a; %#ok<AGROW>
                b=a(1:2:end,[paired {'mode','channels','method'}]);
                b.q_rmse_rad=mean(reshape(err(:,1),2,[]),1)';
                b.tau_rmse_Nm=mean(reshape(err(:,2),2,[]),1)';
                pairTables{end+1}=b; %#ok<AGROW>
                for segment=1:2
                    for group=1:3
                        keep=b.moving==(segment==2) & ...
                            ((group==1) | (b.strong==(group==2)));
                        pair=b(keep,:);
                        tr=a(repelem(keep,2),:);
                        n=height(pair);
                        assert(n>0 && n==numel(unique(pair.pair_id)));
                        inertiaErr=tr.ratio_hat-tr.ratio;
                        hzErr=tr.hz_hat-tr.hz;
                        nr=sort(pair.q_rmse_rad);
                        nt=sort(pair.tau_rmse_Nm);
                        interior=abs((tr.ratio_hat-0.5)*8-round((tr.ratio_hat-0.5)*8))>1e-8 | ...
                            abs((tr.hz_hat-130)/40-round((tr.hz_hat-130)/40))>1e-8;
                        summaries{end+1}=table(modes(noise),features(enhanced),model, ...
                            segments(segment),groups(group),n,height(tr), ...
                            mean(nr),mean(nt),nr(ceil(0.95*n)),nt(ceil(0.95*n)), ...
                            nr(end),nt(end),sqrt(mean(inertiaErr.^2)), ...
                            nnz(isfinite(hzErr)),sqrt(mean(hzErr.^2,'omitnan')), ...
                            nnz(interior & k>=4),min(tr.fresh),max(tr.fresh), ...
                            'VariableNames',{'mode','channels','method','start','group', ...
                            'pairs','traces','mean_q_rad','mean_tau_Nm','p95_q_rad', ...
                            'p95_tau_Nm','max_q_rad','max_tau_Nm','ratio_rmse', ...
                            'hz_available','hz_rmse','subgrid_traces','min_fresh','max_fresh'}); %#ok<AGROW>
                    end
                end
            end
        end
    end
    summary=vertcat(summaries{:});
    a=vertcat(traceTables{:});
    b=vertcat(pairTables{:});
    assert(height(a)==384*4*numel(frozen{1}.methods) && height(a)==2*height(b));
    out=fullfile(root,'results');
    for stage=["baseline","refined"]
        prefix="continuous_id_";
        if stage=="refined"
            prefix="continuous_id_refined_";
        end
        choose=@(x)x((x.method=="refined")== (stage=="refined"),:);
        writetable(choose(a),fullfile(out,prefix+"traces.csv"));
        writetable(choose(b),fullfile(out,prefix+"pairs.csv"));
        writetable(choose(summary),fullfile(out,prefix+"summary.csv"));
    end
    writetable(vertcat(checks{:}),fullfile(out,'continuous_id_updates.csv'));
    disp(summary(summary.start=="rest" & summary.group=="overall", ...
        {'mode','channels','method','mean_q_rad','mean_tau_Nm','ratio_rmse','hz_rmse'}));
end
