% AS-007. Generate or exactly reproduce the locked synthetic dataset.
% CSV contains identities, settings and hashes, never a test performance.
buildVirtualSet(fileparts(fileparts(mfilename('fullpath'))));

function buildVirtualSet(root)
    d=ascope.design(root);
    p=ascope.parameters();
    parent=fullfile(root,'data','raw','ak60_v1');
    if ~isfolder(parent)
        mkdir(parent);
    end
    manifest=table();
    for fold=["train","val","test"]
        ids=find(d.meta.split==fold);
        meta=d.meta(ids,:);
        n=height(meta);
        assert(mod(n,2)==0 && all(meta.pair_id(1:2:end)==meta.pair_id(2:2:end)));
        t=d.t;
        cmd=d.command(:,ids);
        timer=tic;
        y=ascope.rollout(p,cmd,meta.ratio,meta.q0);
        % Measurements never enter the simulator. Identical noise stream in A/B.
        signals=zeros(numel(t),8,n,'single');
        truth=zeros(numel(t),15,n,'single');
        input_fields=["command","angle","speed","age","repeat","i","temp","stamp"];
        target_fields=["q","w","tau","a","v","i","temp","integ","applied", ...
            "raw","u","demand","voltage","fric","bristle"];
        meta.observation_seed=meta.seed+1000000;
        for j=1:n
            obs=ascope.observe(t,[y.a(:,j) y.v(:,j) y.i(:,j) y.temp(:,j)], ...
                meta.observation_seed(j),"nominal");
            signals(:,:,j)=single([cmd(:,j) obs.q obs.w obs.age obs.repeat obs.i obs.temp obs.stamp]);
            for k=1:numel(target_fields)
                truth(:,k,j)=single(y.(target_fields(k))(:,j));
            end
        end
        clear y
        meta.num_samples=repmat(numel(t),n,1);
        meta.local_column=(1:n)';
        meta.generator=repmat(p.revision,n,1);
        meta.status=repmat("generated",n,1);
        meta.command_sha256=ascope.wavehash(signals(:,1,:));
        meta.signals_sha256=ascope.wavehash(signals);
        meta.truth_sha256=ascope.wavehash(truth);
        meta.future_sha256=ascope.wavehash(signals(1001:end,1,:));
        assert(all(meta.future_sha256(1:2:end)==meta.future_sha256(2:2:end)));
        assert(size(signals,1)==6001 && all(signals(:,4,:)>=0,'all'));
        assert(all(signals(:,1,:)==reshape(single(cmd),numel(t),1,n),'all'));
        % Do not silently replace a different generated version.
        dest=fullfile(parent,fold);
        if ~isfolder(dest)
            mkdir(dest);
        end
        files=[fullfile(dest,'signals.mat') fullfile(dest,'truth.mat')];
        if any(isfile(files))
            assert(all(isfile(files)),'Incomplete previous dataset. Inspect before rebuilding.');
        else
            save(files(1),'signals','input_fields','t','-v7');
            save(files(2),'truth','target_fields','t','-v7');
        end
        x=load(files(1)); z=load(files(2));
        assert(isequal(x.t,t,z.t) && isequal(x.input_fields,input_fields) && ...
            isequal(z.target_fields,target_fields));
        assert(isequal(x.signals,signals) && isequal(z.truth,truth), ...
            'Stored data differ. Create a different version instead of overwriting.');
        clear x z signals truth
        manifest=[manifest;meta]; %#ok<AGROW>
        fprintf('%s: %d traces, %d samples per trace, disk replay OK, %.2f s\n', ...
            fold,n,numel(t),toc(timer));
    end
    assert(height(manifest)==236 && numel(unique(manifest.command_sha256))==236);
    assert(numel(unique(manifest.future_sha256))==118);
    assert(numel(unique(manifest.signals_sha256))==236);
    assert(numel(unique(manifest.truth_sha256))==236);
    out=fullfile(root,'results','ak60_manifest.csv');
    if isfile(out)
        old=readtable(out,'TextType','string','VariableNamingRule','preserve');
        assert(isequal(old.trace_id,manifest.trace_id) && ...
            isequal(old.signals_sha256,manifest.signals_sha256) && ...
            isequal(old.truth_sha256,manifest.truth_sha256), ...
            'A different manifest exists. Check local data against frozen revision.');
    else
        writetable(manifest,out);
    end
end
