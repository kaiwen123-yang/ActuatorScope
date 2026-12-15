function profile_scale()
% Standalone synthetic GPU benchmark. Only run from a separate -batch process.
% This intentionally opts in to forward compatibility in this session only.
% Use a local device with adequate free memory and no latency-critical work.
out=fullfile(fileparts(fileparts(mfilename('fullpath'))),'local','compute');
if ~isfolder(out), mkdir(out); end
before=parallel.gpu.enableCUDAForwardCompatibility();
guard=onCleanup(@()parallel.gpu.enableCUDAForwardCompatibility(before));
if ~canUseGPU, parallel.gpu.enableCUDAForwardCompatibility(true); end
dev=gpuDevice;
mark(out,0);
fprintf('Memory before cases: %.1f MiB free\n',dev.AvailableMemory/2^20);
% B T width heads depth, small v2-size anchor then longer sequences.
grid=[48 50 32 4 1; 32 200 64 4 2; 16 500 64 4 2; ...
    16 1000 64 4 2; 8 1000 128 8 4; 4 2000 64 4 2];
rng(59206,'twister');
rec=table();
for j=1:size(grid,1)
    wait(dev);
    mark(out,j);
    if dev.AvailableMemory<5*2^30
        fprintf('Skipped %d onward for available memory.\n',j); break
    end
    try
        row=runCase(j,grid(j,:),dev);
        rec=[rec;row]; %#ok<AGROW>
        disp(row);
        writetable(rec,fullfile(out,'scale.csv'));
    catch ex
        fprintf('Stopping on case %d: %s\n%s\n',j,ex.identifier,ex.message);
        break
    end
end
mark(out,99);
fprintf('Completed %d / %d cases.\n',height(rec),size(grid,1));
end

function mark(out,k)
f=fopen(fullfile(out,'active.txt'),'w');
fprintf(f,'%d %d',feature('getpid'),k);
fclose(f);
end

function r=runCase(k,g,dev)
B=g(1); T=g(2); W=g(3); H=g(4); D=g(5);
layers=[sequenceInputLayer(10,Normalization="none",Name="input"); ...
    fullyConnectedLayer(W,Name="embed")];
last="embed";
for j=1:D
    layers=[layers;selfAttentionLayer(H,W,Name="att"+j); ...
        additionLayer(2,Name="addA"+j);layerNormalizationLayer(Name="normA"+j); ...
        fullyConnectedLayer(2*W);reluLayer;fullyConnectedLayer(W); ...
        additionLayer(2,Name="addB"+j);layerNormalizationLayer(Name="normB"+j)]; %#ok<AGROW>
end
layers=[layers;globalAveragePooling1dLayer;fullyConnectedLayer(64);tanhLayer;fullyConnectedLayer(200)];
net=dlnetwork(layers,Initialize=false);
for j=1:D
    net=connectLayers(net,last,"addA"+j+"/in2");
    net=connectLayers(net,"normA"+j,"addB"+j+"/in2");
    last="normB"+j;
end
net=initialize(net);
params=sum(cellfun(@numel,net.Learnables.Value));
x=dlarray(randn(10,T,B,'single'),'CTB');
y=dlarray(randn(200,B,'single'),'CB');
% Use the very same init and values for GPU. CPU parity on the anchor only.
if k==1
    [~,control]=dlfeval(@lossFn,net,x,y);
end
n=dlupdate(@gpuArray,net);
x=gpuArray(x); y=gpuArray(y); m=[];v=[];
assert(isa(extractdata(x),'gpuArray'));
wait(dev); a=dev.AvailableMemory/2^20;
ms=zeros(10,1); low=a;
for iter=1:10
    wait(dev); timer=tic;
    [loss,grad]=dlfeval(@lossFn,n,x,y);
    [n,m,v]=adamupdate(n,grad,m,v,iter,.001);
    wait(dev);
    ms(iter)=1e3*toc(timer);
    low=min(low,dev.AvailableMemory/2^20);
    assert(isa(extractdata(loss),'gpuArray') && isfinite(gather(extractdata(loss))));
    if iter==1
        startLoss=double(gather(extractdata(loss)));
        if k==1
            den=0; num=0;
            for q=1:height(control)
                c=double(extractdata(control.Value{q}));
                z=double(gather(extractdata(grad.Value{q})));
                den=den+sum(c.^2,'all'); num=num+sum((z-c).^2,'all');
            end
            assert(sqrt(num/den)<1e-3,'Gradient parity failed.');
        end
    end
end
endLoss=double(gather(extractdata(loss)));
fullScore=B*H*D*T^2*4/2^20;
r=table(k,B,T,W,H,D,params,fullScore,ms(1),median(ms(3:10)), ...
    min(ms(3:10)),max(ms(3:10)),a,low,startLoss,endLoss,'VariableNames', ...
    {'case_id','batch','tokens','width','heads','depth','params','score_copy_MiB', ...
    'first_ms','median_ms','min_ms','max_ms','free_start_MiB','free_low_after_step_MiB', ...
    'loss_initial','loss_end'});
end
function [loss,grad]=lossFn(net,x,y)
value=forward(net,x);
loss=mean((value-y).^2,'all');
grad=dlgradient(loss,net.Learnables);
end
