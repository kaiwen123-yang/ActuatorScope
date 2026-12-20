function p21_export(root,previous,work,split,offsets,models)
% P21, simulation only. Use each actuator's own motor-side observations.
% Never use load angle, unquantized current or shaft moment as online inputs.
arguments
    root (1,1) string
    previous (1,1) string
    work (1,1) string
    split (1,1) string
    offsets (1,:) double
    models (1,:) string = ["L1","L2","L3b","L4a"]
end
assert(ismember(split,["train","dev"]))
training=split=="train";
assert(all(ismember(offsets,0:32:(224+768*training))))
assert(all(ismember(models,["L1","L2","L3b","L4a","L3a","L4b","L4c"])))
path=fullfile(work,"data",split);
if ~isfolder(path)
    mkdir(path)
end
here=fileparts(mfilename("fullpath"));
source=struct();
for name=["p20_config","p20_sim","p21_export"]
    source.(name)=strrep(fileread(fullfile(here,name+".m")),sprintf('\r\n'),newline);
end
for offset=offsets
    folder=fullfile(root,split,sprintf('%04d',offset));
    receipt=fileread(fullfile(folder,"done.json"));
    record=jsondecode(receipt);
    assert(record.identity.first==offset && record.identity.seed==19122002-training)
    assert(strcmp(record.identity.version,'P19-RK4-64-v1') && record.identity.digital)
    d=load(fullfile(folder,"inputs.mat"),"u","plan","gain","ref","key","feedback_step");
    p=load(fullfile(folder,"labels.mat"),"params","mech","external","key");
    assert(isequal(p.key,d.key) && d.feedback_step==1e-4)
    n=size(d.u,1);
    assert(n==256 && isequal(double(d.key(:,2)),repelem((offset:offset+31)',8)))
    for model=models
        dest=fullfile(path,sprintf('%04d_%s.mat',offset,model));
        cfg=p20_config(model,32);
        if isfile(dest)
            m=load(dest,"complete","receipt","source","cfg","key");
            assert(m.complete && isequal(m.receipt,receipt) && isequal(m.source,source) && ...
                isequal(m.cfg,cfg) && isequal(m.key,d.key))
            continue
        end
        timer=tic;
        [s,h]=p20_sim(cfg,p.params,p.mech,d.u,zeros(n,1),p.external(:,1:240));
        motor=h(:,:,[6 2]); % before the tick: reflected motor angle and Iq
        if training
            i=repmat((1:n)',7,1);
            [~,future]=p20_sim(cfg,p.params(i,:),p.mech(i,:),reshape(d.plan,n*7,200), ...
                d.gain(:),p.external(i,241:end),s(i,:));
            full=reshape(future(:,:,1:3),n,7,200,3);
            sample=1:5:200;
        else
            z=load(fullfile(previous,"rk32",sprintf('%s_%04d.mat',model,offset)), ...
                "trace","key","cut","complete","cfg","receipt","history","historyExamples","sources");
            assert(z.complete && isequal(z.key,d.key) && isequal(z.cfg,cfg) && isequal(z.receipt,receipt))
            assert(isequal(z.sources.p20_sim,source.p20_sim) && isequal(z.sources.p20_config,source.p20_config))
            assert(isequal(s,z.cut) && isequal(h(:,:,1:3),z.history) && isequal(h(1:8,:,:),z.historyExamples))
            sample=1:200;
            full=z.trace;
        end
        target=single(full(:,:,sample,:));
        score=1000*sqrt(mean((full(:,:,:,1)-reshape(d.ref,n,1,200)).^2,3));
        assert(all(isfinite(target),"all") && all(isfinite(score),"all"))
        key=d.key;
        complete=true;
        seconds=toc(timer);
        tmp=dest+".part.mat";
        save(tmp,"motor","key","target","score","sample","source","receipt","cfg","complete","seconds","-v7")
        movefile(tmp,dest)
        fprintf('%s %04d %s %.2fs\n',split,offset,model,seconds)
    end
end
end
