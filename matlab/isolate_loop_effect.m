% AS-006N. Replay only J validation. Run from the repository root with
% run('matlab/isolate_loop_effect.m'). No training, model selection or hardware.
isolateEffect(fileparts(fileparts(mfilename('fullpath'))));

function isolateEffect(root)
    d=ascope.jitter_design();
    mask=d.meta.split=="val";
    ref=d.command(:,mask);
    meta=d.meta(mask,:);
    n=height(meta);
    assert(n==192 && all(ismember(meta.ratio,[0.5 1])));
    assert(all(meta.member(1:2:end)=="A" & meta.member(2:2:end)=="B"));
    paired={'pair_id','q0','cut','ratio','strong','order_only','common','duration'};
    assert(isequal(meta(1:2:end,paired),meta(2:2:end,paired)));
    assert(numel(unique(meta.pair_id))==96 && nnz(meta.strong)==96);
    p=ascope.parameters();
    assert(p.delay==1 && p.Ts==0.001 && p.sub==8);
    % Every discarded command equals q0. At equilibrium the two angles
    % remain q0 and all electrical, controller and thermal deviations vanish.
    rows=meta.cut'+(-50:200)';
    u=zeros(size(rows));
    for k=1:n
        assert(meta.common(k)+meta.duration(k)<=38);
        assert(all(ref(1:rows(1,k),k)==meta.q0(k)));
        u(:,k)=ref(rows(:,k),k);
    end
    assert(isequal(u(51:end,1:2:end),u(51:end,2:2:end)));
    results=fullfile(root,'results');
    manifest=readtable(fullfile(results,'jitter_manifest.csv'),'TextType','string');
    assert(all(ismember(manifest.split,["train","val"])));
    states=cell(1,4);
    steps=[8 16 16 32];
    sources=["ideal" "ideal" "sampled" "sampled"];
    for j=1:4
        p.sub=steps(j);
        if sources(j)=="ideal"
            y=ascope.rollout(p,u,meta.ratio,meta.q0);
        else
            y=ascope.current_loop(p,u,meta.ratio,meta.q0);
        end
        if j==1 || j==3
            m=manifest(manifest.split=="val" & manifest.source==sources(j),:);
            assert(all(m.sub==p.sub) && isequal(m.trace_id,meta.trace_id));
            verifyReplay(root,m,meta,y,rows,d.t,ref,sources(j));
        end
        states{j}=cat(3,y.q(52:end,:),y.tau(52:end,:));
        assert(isequal(size(states{j}),[200 192 2]));
    end

    % The signed trajectory differences telescope. Their norms do not add.
    total=states{3}-states{1};
    grid=states{2}-states{1};
    loop=states{3}-states{2};
    assert(max(abs(total-grid-loop),[],'all')<1e-12);
    labels=["ideal8_to_ideal16","ideal16_to_sampled16", ...
        "sampled16_to_sampled32","ideal8_to_sampled16"];
    contrasts={grid,loop,states{4}-states{3},total};
    traces=cell(4,1); pairs=cell(4,1); summaries=cell(4,3);
    for j=1:4
        score=reshape(sqrt(mean(contrasts{j}.^2,1)),n,2);
        a=meta(:,{'trace_id','pair_id','member','strong','cut','ratio','order_only'});
        a.contrast=repmat(labels(j),n,1);
        a.q_rms_rad=score(:,1);
        a.tau_rms_Nm=score(:,2);
        traces{j}=a;
        b=a(1:2:end,{'pair_id','strong','cut','ratio','order_only','contrast'});
        b.q_rms_rad=(score(1:2:end,1)+score(2:2:end,1))/2;
        b.tau_rms_Nm=(score(1:2:end,2)+score(2:2:end,2))/2;
        pairs{j}=b;
        groups=["overall","strong","weak"];
        for k=1:3
            sel=(k==1) | (b.strong==(k==2));
            g=b(sel,:);
            h=a(repelem(sel,2),:);
            [qMax,iq]=max(g.q_rms_rad);
            [tauMax,it]=max(g.tau_rms_Nm);
            [qa,ia]=max(h.q_rms_rad);
            [ta,ib]=max(h.tau_rms_Nm);
            summaries{j,k}=table(labels(j),groups(k),height(g),height(h), ...
                mean(g.q_rms_rad),mean(g.tau_rms_Nm),qMax,g.pair_id(iq), ...
                tauMax,g.pair_id(it),qa,h.trace_id(ia),ta,h.trace_id(ib), ...
                'VariableNames',{'contrast','group','pairs','traces', ...
                'pair_mean_q_rad','pair_mean_tau_Nm','pair_max_q_rad','pair_q_id', ...
                'pair_max_tau_Nm','pair_tau_id','trace_max_q_rad','trace_q_id', ...
                'trace_max_tau_Nm','trace_tau_id'});
        end
    end
    traceTable=vertcat(traces{:}); pairTable=vertcat(pairs{:}); summary=vertcat(summaries{:});
    assert(height(traceTable)==768 && height(pairTable)==384 && height(summary)==12);
    assert(all(isfinite(traceTable{:,{'q_rms_rad','tau_rms_Nm'}}),'all'));
    assert(all(abs(pairs{4}.q_rms_rad-pairs{2}.q_rms_rad)<=pairs{1}.q_rms_rad+1e-12));
    assert(all(abs(pairs{4}.tau_rms_Nm-pairs{2}.tau_rms_Nm)<=pairs{1}.tau_rms_Nm+1e-12));
    for unit=["q_rms_rad","tau_rms_Nm"]
        level=max(pairs{1}.(unit),pairs{3}.(unit));
        assert(all(level>0));
        ratio=pairs{2}.(unit)./level;
        fprintf('%s: %d of %d contrasts exceed both grid changes, minimum ratio %.8g.\n', ...
            unit,nnz(ratio>1),numel(ratio),min(ratio));
    end
    writetable(traceTable,fullfile(results,'loop_effect_traces.csv'));
    writetable(pairTable,fullfile(results,'loop_effect_pairs.csv'));
    writetable(summary,fullfile(results,'loop_effect_summary.csv'));
    disp(summary(:,1:8));
end

function verifyReplay(root,m,meta,y,rows,t,ref,source)
    assert(any(source==["ideal","sampled"]));
    dirName=fullfile(root,'data','raw','jitter_v2',source,'val');
    x=load(fullfile(dirName,'signals.mat'),'signals','obsFields','t');
    z=load(fullfile(dirName,'truth.mat'),'truth','targetFields','t');
    assert(isequal(x.t,t,z.t) && isequal(m.local_column,(1:192)'));
    assert(isequal(m.cut,meta.cut) && isequal(m.seed,meta.seed) && isequal(m.ratio,meta.ratio));
    assert(isequal(size(x.signals),[2001 8 192]) && isequal(size(z.truth),[2001 15 192]));
    assert(isequal(z.targetFields,["q","w","tau","a","v","i","temp","integ", ...
        "applied","raw","u","demand","voltage","fric","bristle"]));
    assert(x.obsFields(1)=="command" && isequal(squeeze(x.signals(:,1,:)),single(ref)));
    assert(isequal(ascope.wavehash(x.signals),m.signals_sha256));
    assert(isequal(ascope.wavehash(x.signals(:,1,:)),m.command_sha256));
    assert(isequal(ascope.wavehash(z.truth),m.truth_sha256));
    for k=1:192
        for col=1:15
            assert(isequal(single(y.(z.targetFields(col))(:,k)),z.truth(rows(:,k),col,k)), ...
                'Replay mismatch for %s, %s.',m.trace_id(k),z.targetFields(col));
        end
    end
    fprintf('%s J validation: 192 traces x 251 rows x 15 fields reproduced.\n',source);
end
