function forecast_trial(kind,seed,trainDomain,h,replay)
% One CPU development fit, no formal test access. Run from matlab/.
arguments
    kind (1,1) string {mustBeMember(kind,["MLP","GRU","TCN","Attn","Direct","Linear","Features","Kernel"])}
    seed (1,1) double
    trainDomain (1,1) string {mustBeMember(trainDomain,["ideal","sampled"])} = "ideal"
    h (1,1) double {mustBeMember(h,[10 50])} = 50
    replay (1,1) logical = false
end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'local','forecast_v2');
if ~isfolder(folder)
    mkdir(folder);
end
[a,ya]=ascope.development_windows(root,"v1","train");
[b,yb]=ascope.development_windows(root,trainDomain,"train");
d.past=cat(3,a.past,b.past);
d.plan=[a.plan b.plan];
[x,f,ori,plan]=ascope.forecast_inputs(d,h);
y=([ya yb]-plan).*ori/.1;
assert(isequal(size(y),[200 288]));
neural=ismember(kind,["MLP","GRU","TCN","Attn"]);
saveTo=fullfile(folder,kind+"_"+trainDomain+"_h"+h+"_s"+seed+".mat");
timer=tic;
if replay
    assert(isfile(saveTo),'Missing frozen model for replay.');
elseif neural
    assert(ismember(seed,5101:5103));
    [model,info]=ascope.fit_small(kind,x,y,seed,50);
else
    assert(seed==0);
    [model,info]=learnFixed(kind,x,f,y);
end
% Freeze model before any validation file is accessed.
if ~replay
    trainingSeconds=toc(timer);
    save(saveTo,'model','kind','seed','h','trainDomain','info','trainingSeconds');
end
fixed=load(saveTo);
assert(fixed.kind==kind && fixed.seed==seed && fixed.trainDomain==trainDomain && fixed.h==h);
outputs=struct();
for domain=["v1","ideal","sampled"]
    obs=ascope.development_windows(root,domain,"val");
    [xx,ff,signs,r]=ascope.forecast_inputs(obs,h);
    if neural
        residual=ascope.predict_small(fixed.model,kind,xx);
    else
        residual=forecastFixed(fixed.model,kind,xx,ff);
    end
    q=r+.1*signs.*residual;
    assert(all(isfinite(q),'all') && isequal(size(q),size(r)));
    outputs.(domain)=q;
end
if replay
    for key=["v1","ideal","sampled"]
        assert(max(abs(outputs.(key)-fixed.outputs.(key)),[],'all')<1e-7, ...
            'Cached forecasts do not match a fresh forward pass.');
    end
else
    save(saveTo,'outputs','-append');
    fprintf('%s h%d seed%d on %s: %d updates, %.2fs\n',kind,h,seed,trainDomain,info.updates,trainingSeconds);
end
end

function [model,info]=learnFixed(kind,x,f,y)
    info=struct('params',0,'updates',0);
    model=struct('mean',mean(y,2));
    if kind=="Direct"
        return
    end
    if kind=="Linear"
        % Fixed dimensionless scales, exactly the input seen by the MLP.
        f=double(reshape(x,500,[]));
        model.mu=mean(f,2);
        model.scale=ones(size(model.mu));
    else
        model.mu=mean(f,2);
        model.scale=max(std(f,0,2),1e-6);
    end
    z=(f-model.mu)./model.scale;
    delta=y-model.mean;
    if kind=="Kernel"
        % Fixed-bandwidth Gaussian kernel on causal engineered summaries.
        model.support=z;
        gram=gaussian(z,z);
        model.weight=delta/(gram+0.01*eye(size(gram)));
    else
        model.weight=(delta/(z'*z+eye(size(z,2))))*z';
    end
    info.params=numel(model.weight)+numel(model.mean);
end

function out=forecastFixed(m,kind,x,f)
    if kind=="Direct"
        out=zeros(200,size(x,3));
        return
    end
    if kind=="Linear"
        f=double(reshape(x,500,[]));
    end
    z=(f-m.mu)./m.scale;
    if kind=="Kernel"
        z=gaussian(m.support,z);
    end
    out=m.mean+m.weight*z;
end

function g=gaussian(a,b)
    d2=sum(a.^2,1)'+sum(b.^2,1)-2*(a'*b);
    g=exp(-max(0,d2)/(2*size(a,1)));
end
