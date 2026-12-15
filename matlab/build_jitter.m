% AS-007J2. Two source models on identical development inputs, no test data.
buildJitter(fileparts(fileparts(mfilename('fullpath'))));

function buildJitter(root)
    d=ascope.jitter_design();
    p=ascope.parameters();
    t=d.t;
    assert(isequal(size(d.command),[2001 384]) && numel(t)==2001)
    assert(all(ismember(d.meta.split,["train","val"])));
    index=table();
    for source=["ideal","sampled"]
        for split=["train","val"]
            m=d.meta(d.meta.split==split,:);
            request=d.command(:,d.meta.split==split);
            assert(height(m)==192 && all(m.pair_id(1:2:end)==m.pair_id(2:2:end)));
            ticSource=tic;
            if source=="ideal"
                p.sub=8;
                plant=ascope.rollout(p,request,m.ratio,m.q0);
            else
                p.sub=16;
                plant=ascope.current_loop(p,request,m.ratio,m.q0);
            end
            n=height(m);
            obsFields=["command","angle","speed","age","repeat","i","temp","stamp"];
            targetFields=["q","w","tau","a","v","i","temp","integ","applied", ...
                "raw","u","demand","voltage","fric","bristle"];
            signals=zeros(numel(t),numel(obsFields),n,'single');
            truth=zeros(numel(t),numel(targetFields),n,'single');
            m.obs_seed=4000000+m.seed;
            for j=1:n
                if source=="ideal"
                    i=plant.i(:,j);
                else
                    i=plant.iSense(:,j);
                end
                obs=ascope.observe(t,[plant.a(:,j) plant.v(:,j) i plant.temp(:,j)],m.obs_seed(j),"nominal");
                signals(:,:,j)=single([request(:,j) obs.q obs.w obs.age obs.repeat obs.i obs.temp obs.stamp]);
                for k=1:numel(targetFields)
                    truth(:,k,j)=single(plant.(targetFields(k))(:,j));
                end
            end
            clear plant
            m.source=repmat(source,n,1);
            m.sub=repmat(p.sub,n,1);
            m.local_column=(1:n)';
            m.command_sha256=ascope.wavehash(signals(:,1,:));
            m.signals_sha256=ascope.wavehash(signals);
            m.truth_sha256=ascope.wavehash(truth);
            base=fullfile(root,'data','raw','jitter_v2',source,split);
            if ~isfolder(base)
                mkdir(base);
            end
            inputPath=fullfile(base,'signals.mat');
            labelPath=fullfile(base,'truth.mat');
            if ~isfile(inputPath) && ~isfile(labelPath)
                save(inputPath,'signals','obsFields','t','-v7');
                save(labelPath,'truth','targetFields','t','-v7');
            end
            x=load(inputPath); z=load(labelPath);
            assert(isequal(x.signals,signals) && isequal(z.truth,truth) && ...
                isequal(x.t,t,z.t) && isequal(obsFields,x.obsFields) && isequal(targetFields,z.targetFields), ...
                'Numerics differ. Keep existing records and create a new release.');
            assert(numel(unique(m.command_sha256))==n && numel(unique(m.truth_sha256))==n);
            assert(all(abs(double(truth(:,1,:)))<2,'all') && all(abs(double(truth(:,6,:)))<50,'all'), ...
                'Gross divergence in synthetic parameters. Retain failed records for diagnosis.');
            fprintf('%s %s %d records, %.2fs.\n',source,split,n,toc(ticSource));
            index=[index;m]; %#ok<AGROW>
        end
    end
    assert(height(index)==768 && numel(unique(index.command_sha256))==384);
    assert(numel(unique(index.truth_sha256))==768);
    assert(isequal(index.command_sha256(1:384),index.command_sha256(385:768)));
    out=fullfile(root,'results','jitter_manifest.csv');
    if ~isfile(out)
        writetable(index,out);
    end
    saved=readtable(out,'TextType','string','VariableNamingRule','preserve');
    assert(isequal(saved.signals_sha256,index.signals_sha256) && ...
        isequal(saved.truth_sha256,index.truth_sha256) && isequal(saved.trace_id,index.trace_id));
end
