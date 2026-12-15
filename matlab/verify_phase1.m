% AS-007. Audit all arrays but never evaluate outcomes on val/test.
verifyDataset(fileparts(fileparts(mfilename('fullpath'))));

function verifyDataset(root)
    base=fullfile(root,'data','raw','ak60_v1');
    manifest=readtable(fullfile(root,'results','ak60_manifest.csv'), ...
        'TextType','string','VariableNamingRule','preserve');
    d=ascope.design(root);
    assert(height(manifest)==236 && numel(unique(manifest.trace_id))==236 && ...
        numel(unique(manifest.future_sha256))==118);
    for fold=["train" "val" "test"]
        m=manifest(manifest.split==fold,:);
        ids=find(d.meta.split==fold);
        assert(isequal(m.trace_id,d.meta.trace_id(ids)) && ...
            isequal(m.member,d.meta.member(ids)) && isequal(m.seed,d.meta.seed(ids)));
        assert(isequal(m.local_column,(1:height(m))') && isequal(m.pair_id,d.meta.pair_id(ids)));
        assert(isequal(m.scenario_id,d.meta.scenario_id(ids)) && ...
            isequal(m.ratio,d.meta.ratio(ids)) && isequal(m.freq,d.meta.freq(ids)) && ...
            isequal(m.speed,d.meta.speed(ids)) && max(abs(m.q0-d.meta.q0(ids)))<1e-12);
        r=load(fullfile(base,fold,'signals.mat'));
        z=load(fullfile(base,fold,'truth.mat'));
        assert(isequal(r.t,z.t,d.t) && isequal(size(r.signals),[6001 8 height(m)]) ...
            && isequal(size(z.truth),[6001 15 height(m)]));
        assert(isequal(r.input_fields,["command","angle","speed","age","repeat","i","temp","stamp"]));
        assert(isequal(z.target_fields(1:3),["q","w","tau"]));
        assert(isequal(ascope.wavehash(r.signals),m.signals_sha256));
        assert(isequal(ascope.wavehash(z.truth),m.truth_sha256));
        assert(isequal(ascope.wavehash(r.signals(:,1,:)),m.command_sha256));
        assert(isequal(ascope.wavehash(r.signals(1001:end,1,:)),m.future_sha256));
        assert(isequal(squeeze(r.signals(:,1,:)),single(d.command(:,ids))));
        assert(isequal(m.future_sha256(1:2:end),m.future_sha256(2:2:end)));
        stamps=squeeze(r.signals(:,8,:));
        assert(max(abs(double(stamps)+double(squeeze(r.signals(:,4,:)))-d.t),[],'all')<1e-6);
        assert(all(diff(stamps,1,1)>=0,'all'));
        % Replace every signal that was not available at the forecast cut.
        for enhanced=[false true]
            for H=[10 50 200]
                [past,plan]=ascope.window(r.signals,1001,H,200,enhanced);
                corrupt=r.signals;
                corrupt(1001:end,2:end,:)=NaN;
                corrupt(1201:end,1,:)=NaN;
                corrupt(1:1000-H,:,:)=NaN;
                [testPast,testPlan]=ascope.window(corrupt,1001,H,200,enhanced);
                assert(isequal(past,testPast) && isequal(plan,testPlan));
                assert(size(past,2)==5+2*enhanced && size(plan,1)==200);
            end
        end
        fprintf('%s: %d arrays checked, inputs passed all mask tests.\n',fold,2*height(m));
        if fold=="train"
            trainingAudit(m,r.signals,z.truth,root);
        end
    end
end

function trainingAudit(m,s,y,root)
    a=1:2:height(m); b=a+1;
    assert(isequal(m.pair_id(a),m.pair_id(b)));
    short=ascope.window(s,1001,10,200,true);
    long=ascope.window(s,1001,50,200,true);
    matched=squeeze(all(short(:,:,a)==short(:,:,b),[1 2]));
    assert(~any(all(long(:,:,a)==long(:,:,b),[1 2]),'all'));
    assert(isequal(s(991:end,1,a),s(991:end,1,b)));
    strength=abs(squeeze(s(983,1,a))-m.q0(a))>.2;
    elapsed=1002:1201;
    dist=@(k) sqrt(mean((double(squeeze(y(elapsed,k,a)))-double(squeeze(y(elapsed,k,b)))).^2,1))';
    physical=squeeze(max(abs(double(y(991:1000,1,a))-double(y(991:1000,1,b))),[],1))<1e-8;
    limited=squeeze(any(abs(y(983:1000,10,:))>ascopeLimit(),1));
    report=table(m.pair_id(a),strength,matched,physical,limited(a),limited(b),dist(1),dist(3), ...
        'VariableNames',{'pair_id','strong','matched_visible_10ms','matched_load_q_1e_8', ...
        'A_limited','B_limited','delta_q_rms_rad','delta_tau_rms_Nm'});
    assert(height(report)==48);
    writetable(report,fullfile(root,'results','train_history_audit.csv'));
    for g=[true false]
        use=strength==g;
        fprintf('strong=%d pairs=%d matched=%d physical=%d both clipped=%d median distances %.7f rad %.7f Nm\n', ...
            g,nnz(use),nnz(use & matched),nnz(use & physical), ...
            nnz(use & limited(a) & limited(b)),median(report.delta_q_rms_rad(use)), ...
            median(report.delta_tau_rms_Nm(use)));
    end
end

function value=ascopeLimit()
    p=ascope.parameters();
    value=p.uMax;
end
