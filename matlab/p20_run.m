function p20_run(root,work,groups,models,steps)
%P20_RUN Offline MATLAB batch runner. Source/config-locked jobs resume by shard.
arguments
    root (1,1) string
    work (1,1) string
    groups (1,:) double = 0:32:224
    models (1,:) string = ["L0" "L1" "L2" "L3a" "L3b" "L4a" "L4b" "L4c"]
    steps (1,1) double = 32
end
assert(all(ismember(groups,0:32:224)) && numel(unique(groups))==numel(groups))
assert(numel(unique(models))==numel(models))
base=fileparts(mfilename("fullpath"));
sources=struct();
for f=["p20_sim","p20_config","p20_run"]
    sources.(f)=strrep(fileread(fullfile(base,f+".m")),sprintf('\r\n'),newline);
end
dest=fullfile(work,"rk"+steps);
if ~isfolder(dest)
    mkdir(dest)
end
for g=groups
    src=fullfile(root,"dev",sprintf('%04d',g));
    receipt=fileread(fullfile(src,"done.json"));
    meta=jsondecode(receipt);
    assert(strcmp(meta.identity.version,'P19-RK4-64-v1') && meta.identity.seed==19122002)
    assert(meta.identity.first==g && meta.identity.steps==64 && meta.identity.digital)
    data=load(fullfile(src,"inputs.mat"),"u","plan","gain","key","ref","feedback_step");
    % Explicit simulation parameters and prescribed loads, never prerecorded drive current.
    plant=load(fullfile(src,"labels.mat"),"params","mech","external","key","category");
    assert(isequal(plant.key,data.key) && data.feedback_step==.0001)
    assert(isequal(double(data.key(:,2)),repelem((g:g+31)',8)))
    for name=models
        cfg=p20_config(name,steps);
        file=fullfile(dest,sprintf('%s_%04d.mat',name,g));
        if isfile(file)
            prev=load(file,"sources","receipt","cfg","key","complete");
            assert(prev.complete && isequal(prev.sources,sources) && isequal(prev.cfg,cfg))
            assert(isequal(prev.receipt,receipt) && isequal(prev.key,data.key))
            continue
        end
        timer=tic;
        result=oneRun(data,plant,cfg);
        elapsed=toc(timer);
        result.seconds=elapsed;
        result.sources=sources;
        result.receipt=receipt;
        result.complete=true;
        result.cfg=cfg;
        tmp=file+".partial.mat";
        save(tmp,"-struct","result","-v7")
        assert(~isfile(file))
        movefile(tmp,file)
        fprintf('%s %04d rk%d %.2fs\n',name,g,steps,elapsed)
    end
end
end

function result=oneRun(d,p,cfg)
n=size(d.u,1);
assert(n==256 && isequal(size(d.plan),[n,7,200]))
[cut,h,historyStats]=p20_sim(cfg,p.params,p.mech,d.u,zeros(n,1),p.external(:,1:240));
idx=repmat((1:n)',7,1);
[s,y,diag]=p20_sim(cfg,p.params(idx,:),p.mech(idx,:),reshape(d.plan,n*7,200), ...
    d.gain(:),p.external(idx,241:end),cut(idx,:));
out=reshape(y,n,7,200,11);
% The command FIFO must hide all action differences for the physical delay.
for v=1:4
    use=p.params(:,8)==v;
    early=out(use,:,1:v,[1 2 3 4 5 6 7]);
    assert(all(early==early(:,1,:,:),"all"),'Pre-delay differences')
end
result.key=d.key;
result.ref=d.ref;
result.history=h(:,:,1:3);
result.cut=cut;
result.terminal=reshape(s,n,7,24);
result.historyStats=historyStats;
result.branchStats=reshape(diag,n,7,17);
result.trace=out(:,:,:,1:3);
result.examples=out(1:8,:,:,:);
result.historyExamples=h(1:8,:,:);
result.prices=1000*sqrt(mean((out(:,:,:,1)-reshape(d.ref,n,1,200)).^2,3));
assert(all(isfinite(result.prices),"all"))
end
