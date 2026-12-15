function probe_compute(tryDevice)
% Optional tiny compatibility probe. Use a separate MATLAB -batch process.
% No settings are persisted. Never resets a GPU or changes a training job.
arguments
    tryDevice (1,1) logical = false
end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'local','compute');
if ~isfolder(folder), mkdir(folder); end
name=fullfile(root,'local','forecast_v2','Attn_sampled_h50_s5101.mat');
saved=load(name,'model');
net=saved.model;
[d,y]=ascope.development_windows(root,"v1","train");
[X,~,ori,ref]=ascope.forecast_inputs(d,50);
X=dlarray(permute(X(:,:,1:48),[2 1 3]),'CTB');
Y=dlarray(single((y(:,1:48)-ref(:,1:48)).*ori(1:48)*10),'CB');
fprintf('release=%s params=%d baseGpu=%d batch=48 tokens=50\n',version('-release'), ...
    sum(cellfun(@numel,net.Learnables.Value)),canUseGPU);
[yc,gc,nc]=oneStep(net,X,Y);
cpu=bench(net,X,Y,[],12);
fprintf('CPU forward_backward_Adam median_ms=%.5g\n',cpu);
if ~tryDevice, return; end
original=parallel.gpu.enableCUDAForwardCompatibility();
restore=onCleanup(@()parallel.gpu.enableCUDAForwardCompatibility(original));
try
    if ~canUseGPU, parallel.gpu.enableCUDAForwardCompatibility(true); end
    t=tic;
    dev=gpuDevice;
    fprintf('GPU cc=%s init_seconds=%.4g free_MiB=%.3f compat=%d\n', ...
        dev.ComputeCapability,toc(t),dev.AvailableMemory/2^20, ...
        parallel.gpu.enableCUDAForwardCompatibility());
    assert(dev.AvailableMemory>3*2^30,'Insufficient free memory for isolated probe.');
    wait(dev);
    a=dev.AvailableMemory;
    model=dlupdate(@gpuArray,net);
    xg=gpuArray(X); yg=gpuArray(Y);
    [pred,grad,next]=oneStep(model,xg,yg);
    wait(dev); b=dev.AvailableMemory;
    assert(isa(extractdata(pred),'gpuArray'));
    err=[rel(yc,pred) relTab(gc,grad) relTab(nc.Learnables,next.Learnables)];
    fprintf('relative L2 output=%.7g gradient=%.7g updated_weights=%.7g\n',err);
    assert(all(isfinite(err)) && all(err<[1e-4 1e-3 1e-4]),'Parity check failed.');
    timing=bench(model,xg,yg,dev,12);
    wait(dev);
    fprintf('PASS GPU median_ms=%.5g snapshots_before_after_MiB=%.3f %.3f %.3f\n', ...
        timing,a/2^20,b/2^20,dev.AvailableMemory/2^20);
catch ex
    fprintf('PROBE NOT VALIDATED %s\n%s\n',ex.identifier,ex.message);
    rethrow(ex)
end
end
function [out,g,n]=oneStep(net,x,y)
    [out,g]=dlfeval(@gradients,net,x,y);
    [n,~,~]=adamupdate(net,g,[],[],1,0.001);
end
function [out,g]=gradients(net,x,y)
    out=forward(net,x);
    loss=mean((out-y).^2,'all');
    g=dlgradient(loss,net.Learnables);
end
function m=bench(net,x,y,dev,count)
    times=zeros(count,1);
    for j=1:count
        if ~isempty(dev), wait(dev); end
        timer=tic;
        [~,~,~]=oneStep(net,x,y);
        if ~isempty(dev), wait(dev); end
        times(j)=toc(timer);
    end
    m=1e3*median(times);
end
function e=rel(x,y)
    x=double(extractdata(x)); y=double(gather(extractdata(y)));
    e=norm(y(:)-x(:))/max(norm(x(:)),eps);
end
function e=relTab(a,b)
    num=0; den=0;
    for j=1:height(a)
        x=double(extractdata(a.Value{j}));
        y=double(gather(extractdata(b.Value{j})));
        num=num+sum((y-x).^2,'all'); den=den+sum(x.^2,'all');
    end
    e=sqrt(num/max(den,eps));
end
