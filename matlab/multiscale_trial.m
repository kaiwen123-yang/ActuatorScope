function multiscale_trial(history,withCurrent,seed,replay)
% AS-009M. Fixed-size token budget. Uses continuous_v3 train/val only.
arguments
    history (1,1) double {mustBeMember(history,[50 200])}
    withCurrent (1,1) logical
    seed (1,1) double {mustBeMember(seed,[9201 9202 9203])}
    replay (1,1) logical = false
end
root=fileparts(fileparts(mfilename('fullpath')));
base=fullfile(root,'data','raw','continuous_v3');
target=fullfile(root,'local','ms_v3');
if ~isfolder(target), mkdir(target); end
path=fullfile(target,"ms_"+history+"_"+double(withCurrent)+"_"+seed+".mat");
if replay
    trained=load(path);
    assert(trained.seed==seed && trained.history==history && trained.withCurrent==withCurrent);
    pred=forwardPanel(base,trained.net,history,withCurrent);
    assert(max(abs(pred-trained.pred),[],'all')<1e-6,'Prediction replay failed.');
    return
end
A=load(fullfile(base,'train','signals.mat'));
T=load(fullfile(base,'train','truth.mat'),'truth');
[x,s,r]=encode(cat(3,A.past,A.stress),[A.plan A.plan],history,withCurrent);
q=squeeze(T.truth(:,1,:)); tau=squeeze(T.truth(:,3,:));
y=[([q q]-r)/.1;[tau tau]].*s;
assert(isequal(size(x),[13 50 1536]) && isequal(size(y),[400 1536]));
assert(isequal(y(:,1:768),y(:,769:end)));
if ~withCurrent
    assert(all(x(6,:,:)==0,'all'));
end
st=rng; guard=onCleanup(@()rng(st)); rng(seed,'twister');
layers=[sequenceInputLayer(13,Normalization="none",MinLength=50);
    fullyConnectedLayer(32,Name="embed");
    selfAttentionLayer(4,32,Name="attention");
    additionLayer(2,Name="skip1");layerNormalizationLayer(Name="norm");
    fullyConnectedLayer(64);reluLayer;fullyConnectedLayer(32);
    additionLayer(2,Name="skip2");layerNormalizationLayer;
    globalAveragePooling1dLayer;fullyConnectedLayer(64);tanhLayer;fullyConnectedLayer(400)];
model=dlnetwork(layers,Initialize=false);
model=connectLayers(model,"embed","skip1/in2");
model=connectLayers(model,"norm","skip2/in2");
model=initialize(model);
options=trainingOptions("adam",MaxEpochs=24,MiniBatchSize=96, ...
    Shuffle="every-epoch",InitialLearnRate=.002,L2Regularization=.0001, ...
    GradientThreshold=1,ExecutionEnvironment="cpu",Verbose=false, ...
    InputDataFormats="CTB",TargetDataFormats="CB");
start=tic;
[net,run]=trainnet(x,y,model,"mse",options);
elapsed=toc(start);
updates=height(run.TrainingHistory); params=sum(cellfun(@numel,net.Learnables.Value));
assert(updates==384 && all(isfinite(run.TrainingHistory.Loss)));
save(path,'net','updates','params','seed','history','withCurrent','elapsed');
pred=forwardPanel(base,net,history,withCurrent);
save(path,'pred','-append');
fprintf('H=%d I=%d seed=%d params=%d updates=%d train=%.2fs\n', ...
    history,withCurrent,seed,params,updates,elapsed)
end

function pred=forwardPanel(base,net,history,withCurrent)
v=load(fullfile(base,'val','signals.mat'));
pred=zeros(200,384,2,2,'single');
for j=1:2
    if j==1, h=v.past; else, h=v.stress; end
    [xx,sgn,r]=encode(h,v.plan,history,withCurrent);
    h(:,[7 8],:)=NaN;
    if history==50, h(1:150,:,:)=NaN; end
    if ~withCurrent, h(:,6,:)=NaN; end
    assert(isequal(xx,encode(h,v.plan,history,withCurrent)));
    z=extractdata(predict(net,dlarray(xx,'CTB')));
    pred(:,:,1,j)=r+.1*sgn.*z(1:200,:);
    pred(:,:,2,j)=sgn.*z(201:end,:);
end
assert(all(isfinite(pred),'all'));
end

function [x,sgn,r]=encode(h,r,H,readI)
% Each token has 6 past channels, 4 known future targets, time, span, lag.
n=size(r,2);
sgn=sign(r(1,:)-reshape(h(end,1,:),1,n)); sgn(sgn==0)=1;
origin=reshape(r(1,:),1,1,n);
d=reshape(sgn,1,1,n);
h=h(:,1:6,:);
h(:,1:2,:)=(h(:,1:2,:)-origin).*d;
h(:,3,:)=h(:,3,:).*d;
if readI, h(:,6,:)=h(:,6,:).*d; else, h(:,6,:)=0; end
h=h./single([.6 .16 12 .006 1 5]);
if H==50
    past=h(end-49:end,:,:);
    age=(-50:-1)'; span=ones(50,1);
else
    earlier=mean(reshape(h(1:160,:,:),16,10,6,n),1);
    past=cat(1,reshape(earlier,10,6,n),h(161:end,:,:));
    age=[(-192.5:16:-48.5)';(-40:-1)']; span=[16*ones(10,1);ones(40,1)];
end
future=permute(reshape((r-r(1,:)).*sgn/.08,4,50,n),[2 1 3]);
clock=repmat(single([age/200 span/16 linspace(-1,0,50)']),1,1,n);
x=permute(cat(2,past,future,clock),[2 1 3]);
assert(all(isfinite(x),'all'));
end
