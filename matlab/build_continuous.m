% AS-009D. Continuous motion, changing drive and load, no v1/test access.
makeWindows(fileparts(fileparts(mfilename('fullpath'))));

function makeWindows(root)
    parent=fullfile(root,'data','raw','continuous_v3');
    idx=table();
    for batch=1:3
        d=ascope.jitter_design("c"+batch);
        cols=1:192;
        m=d.meta(cols,:);
        % Restore the full 96-cell factorial at each new seed. Remove the
        % original two load categories and draw a continuous load per pair.
        g=RandStream('mt19937ar','Seed',727300+batch);
        rho=.52+.46*rand(g,96,1);
        hz=140+140*rand(g,96,1);
        % Independent random sinusoidal lead-in ends when the preload starts.
        vpk=.35+.65*rand(g,96,1);
        freq=.55+.8*rand(g,96,1);
        direction=2*(rand(g,96,1)>.5)-1;
        m.parent_id=m.pair_id;
        m.ratio=repelem(rho,2); m.hz=repelem(hz,2);
        m.entrySpeed=repelem(direction.*vpk,2);
        m.entryHz=repelem(freq,2);
        m.split(:)="train";
        if batch==3
            m.split(:)="val";
        end
        % 600 ms pre-cut, full forecast 200 ms. First 400 ms not exported.
        cmd=zeros(801,192);
        for j=1:192
            cmd(:,j)=d.command(m.cut(j)+(-600:200),j);
        end
        assert(all(cmd(1:562,:)==m.q0','all') && all(cmd(601,:)==m.q0'));
        init=m.q0;
        for moving=[false true]
            c=cmd;
            q=m;
            if moving
                for j=1:192
                    onset=601-q.duration(j)-q.common(j);
                    dt=((1:onset-1)'-onset)*.001;
                    omega=2*pi*q.entryHz(j);
                    ramp=min(1,max(0,((1:onset-1)'-1)/120));
                    c(1:onset-1,j)=init(j)+q.entrySpeed(j)/omega*sin(omega*dt).* ...
                        (0.5-0.5*cos(pi*ramp));
                end
                suffix="_moving";
            else
                suffix="_rest";
            end
            q.moving=repmat(moving,192,1);
            q.trace_id=q.trace_id+suffix;
            q.pair_id=q.pair_id+suffix;
            q.obs_seed=2200000+q.seed;
            q.first_different_row=601-q.duration-q.common;
            q.original_cut=q.cut;
            q.cut(:)=601;
            q.samples=repmat(801,192,1);
            p=ascope.parameters(); p.sub=16;
            p.inner=struct('hz',q.hz);
            y=ascope.current_loop(p,c,q.ratio,q.q0);
            % State at the instant the preload starts. Excluded from inputs.
            k=sub2ind(size(c),q.first_different_row,(1:192)');
            q.entry_w=y.w(k);
            if moving
                assert(all(abs(q.entry_w)>0.01));
            else
                assert(all(q.entry_w==0));
            end
            % Verify vectorized columns against their individual scalar source.
            for j=[5 117]
                r=p; r.inner.hz=q.hz(j);
                z=ascope.current_loop(r,c(:,j),q.ratio(j),q.q0(j));
                assert(max(abs(z.q-y.q(:,j)))<1e-10 && max(abs(z.tau-y.tau(:,j)))<1e-10);
            end
            t=(0:799)'*.001;
            nom=zeros(200,8,192,'single'); bad=nom;
            for j=1:192
                z=[y.a(1:600,j) y.v(1:600,j) y.iSense(1:600,j) y.temp(1:600,j)];
                nom(:,:,j)=sense(t(1:600),z,q.obs_seed(j),"nominal",c(1:600,j));
                bad(:,:,j)=sense(t(1:600),z,q.obs_seed(j),"stress",c(1:600,j));
            end
            w=single(c(601:800,:));
            target=single(permute(cat(3,y.q(602:801,:),y.w(602:801,:),y.tau(602:801,:)),[1 3 2]));
            assert(isequal(w(:,1:2:end),w(:,2:2:end)) && max(abs(target(:,1,:)),[],'all')<2);
            q.past_sha256=ascope.wavehash(nom);
            q.stress_sha256=ascope.wavehash(bad);
            q.plan_sha256=ascope.wavehash(reshape(w,200,1,[]));
            q.truth_sha256=ascope.wavehash(target);
            q.command_sha256=ascope.wavehash(reshape(single(c),801,1,[]));
            if ~moving
                past=nom; stress=bad; plan=w; truth=target; meta=q;
            else
                past=cat(3,past,nom); stress=cat(3,stress,bad);
                plan=[plan w]; truth=cat(3,truth,target); meta=[meta;q]; %#ok<AGROW> paired rest/moving once
            end
        end
        if batch==1
            keep=struct('past',past,'stress',stress,'plan',plan,'truth',truth,'meta',meta);
            continue
        elseif batch==2
            past=cat(3,keep.past,past); stress=cat(3,keep.stress,stress);
            plan=[keep.plan plan]; truth=cat(3,keep.truth,truth); meta=[keep.meta;meta]; %#ok<AGROW> two train blocks
            clear keep
        end
        meta.local_column=(1:height(meta))';
        fold=meta.split(1);
        assert(all(meta.split==fold) && numel(unique(meta.parent_id))*4==height(meta));
        assert(isequal(meta.pair_id(1:2:end),meta.pair_id(2:2:end)));
        dest=fullfile(parent,fold);
        if ~isfolder(dest)
            mkdir(dest)
        end
        sfile=fullfile(dest,'signals.mat'); yfile=fullfile(dest,'truth.mat');
        if ~isfile(sfile) && ~isfile(yfile)
            save(sfile,'past','stress','plan','-v7');
            save(yfile,'truth','meta','-v7');
        end
        s=load(sfile); z=load(yfile);
        assert(isequal(s.past,past) && isequal(s.stress,stress) && isequal(s.plan,plan));
        assert(isequal(z.truth,truth) && isequal(z.meta,meta));
        fprintf('%s %d windows, %d parents. Peak angle %.4f, peak speed %.3f, peak shaft %.3f\n', ...
            fold,height(meta),numel(unique(meta.parent_id)),max(abs(truth(:,1,:)),[],'all'), ...
            max(abs(truth(:,2,:)),[],'all'),max(abs(truth(:,3,:)),[],'all'));
        idx=[idx;meta]; %#ok<AGROW>
    end
    assert(height(idx)==1152 && numel(unique(idx.parent_id))==288 && ...
        numel(unique(idx.seed))==288 && numel(unique(idx.command_sha256))==1152 && ...
        numel(unique(idx.plan_sha256))==288);
    assert(isequal(idx.pair_id(1:2:end),idx.pair_id(2:2:end)));
    assert(all(idx.ratio>.52 & idx.ratio<.98 & idx.hz>140 & idx.hz<280));
    assert(isempty(intersect(idx.parent_id(idx.split=="train"),idx.parent_id(idx.split=="val"))));
    assert(isempty(intersect(idx.plan_sha256(idx.split=="train"),idx.plan_sha256(idx.split=="val"))));
    file=fullfile(root,'results','continuous_manifest.csv');
    if isfile(file)
        saved=readtable(file,'TextType','string','VariableNamingRule','preserve');
        for k=["trace_id","pair_id","parent_id","split","local_column","truth_sha256", ...
                "command_sha256","past_sha256","stress_sha256","plan_sha256"]
            assert(isequal(saved.(k),idx.(k)));
        end
    else
        writetable(idx,file)
    end
end

function z=sense(t,x,seed,mode,u)
    a=ascope.observe(t,x,seed,mode);
    full=[u a.q a.w a.age a.repeat a.i a.temp a.stamp];
    z=single(full(401:600,:));
end
