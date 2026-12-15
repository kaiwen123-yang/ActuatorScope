function [net,info]=fit_small(kind,X,Y,seed,epochs)
% Quick development diagnostics, one sequence per independent trajectory.
% X: 50 x 10 x observations. Y: 200 x observations, in 0.1 rad units.
old=rng;
guard=onCleanup(@()rng(old));
rng(seed,'twister');
W=32;
inp=sequenceInputLayer(10,Normalization="none",MinLength=50,Name="inputs");
head=[fullyConnectedLayer(64);tanhLayer;fullyConnectedLayer(200)];
switch kind
    case "MLP"
        body=[featureInputLayer(500,Normalization="none"); ...
            fullyConnectedLayer(W);tanhLayer;head];
        net=dlnetwork(body);
    case "GRU"
        net=dlnetwork([inp;gruLayer(W,OutputMode="last");head]);
    case "TCN"
        layers=inp;
        for dilation=[1 3 9 27]
            layers=[layers;convolution1dLayer(3,W,DilationFactor=dilation,Padding="causal"); ...
                reluLayer]; %#ok<AGROW>
        end
        net=dlnetwork([layers;indexing1dLayer("last");head]);
    case "Attn"
        % Bidirectional over a fully known history and a proposed reference.
        layers=[inp;fullyConnectedLayer(W,Name="embed"); ...
            selfAttentionLayer(4,W,Name="attn");additionLayer(2,Name="skip1"); ...
            layerNormalizationLayer(Name="norm1");fullyConnectedLayer(64); ...
            reluLayer;fullyConnectedLayer(W);additionLayer(2,Name="skip2"); ...
            layerNormalizationLayer;globalAveragePooling1dLayer;head];
        net=dlnetwork(layers,Initialize=false);
        net=connectLayers(net,"embed","skip1/in2");
        net=connectLayers(net,"norm1","skip2/in2");
        net=initialize(net);
    otherwise
        error('Unknown architecture');
end
if kind=="MLP"
    trainX=reshape(X,500,[]);
    fmt="CB";
else
    trainX=permute(X,[2 1 3]);
    fmt="CTB";
end
opts=trainingOptions("adam",MaxEpochs=epochs,MiniBatchSize=48, ...
    Shuffle="every-epoch",InitialLearnRate=0.001,L2Regularization=1e-4, ...
    GradientThreshold=1,ExecutionEnvironment="cpu",Verbose=false, ...
    InputDataFormats=fmt,TargetDataFormats="CB");
[net,run]=trainnet(trainX,single(Y),net,"mse",opts);
info=struct('updates',height(run.TrainingHistory), ...
    'params',sum(cellfun(@numel,net.Learnables.Value)));
assert(info.updates==epochs*size(X,3)/48);
end
