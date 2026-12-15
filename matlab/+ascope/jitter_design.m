function d=jitter_design(variant)
%JITTER_DESIGN AS-007J development-only commands. No formal trials or plant.
%   cut is the 1-based row of the new reverse command, not a feedback time.
%   A and B are consecutive, with a shared initial angle and future.
    if nargin==0
        variant="original";
    end
    assert(isscalar(variant) && any(variant==["original","fresh","c1","c2","c3"]));
    if variant=="original"
        layoutSeed=717007; seedBase=810000; prefix="J";
    elseif variant=="fresh"
        layoutSeed=719117; seedBase=910000; prefix="F";
    else
        batch=str2double(extractAfter(variant,1));
        layoutSeed=729100+batch; seedBase=1000000+100000*batch; prefix=upper(variant)+"_";
    end
    clock=(0:2000)';
    d.t=clock*0.001;
    d.command=zeros(numel(clock),384);
    layout=RandStream('mt19937ar','Seed',layoutSeed);
    [di,ci,jr,sg,hi]=ndgrid(1:4,1:3,[0.5 1],[-1 1],[false true]);
    grid=[di(:) ci(:) jr(:) sg(:) hi(:)];
    durations=[4 8 16 24]';
    commonTicks=[6 10 14]';
    % Randomized block signs keep 6 of 12 (duration,common) assignments
    % in each order class at every fixed load, sign and strength.
    flip=false(4,3);
    for c=1:3
        flip(randperm(layout,4,2),c)=true;
    end
    parity=mod((jr(:)==1)+(sg(:)==1)+hi(:),2)==1;
    contrast=xor(flip(sub2ind([4 3],di(:),ci(:))),parity);
    % Randomize cell order and assign complementary contrasts to validation.
    ix=[randperm(layout,96) randperm(layout,96)]';
    grid=grid(ix,:);
    isValidation=(1:192)'>96;
    orders=xor(contrast(ix),isValidation);
    folds=repmat("train",192,1);
    folds(isValidation)="val";
    pair=compose(prefix+"%03d",(1:192)');
    seeds=seedBase+randperm(layout,90000,192)';
    % Unique event times, randomly permuted across folds, 800-1300 ms.
    cuts=800+randperm(layout,501,192)';
    pre=durations(grid(:,1));
    tail=commonTicks(grid(:,2));
    initial=zeros(192,1);
    % Balance which member has the larger mean preload within every
    % split x intensity x direction x load block of unequal-mean pairs.
    key=8*isValidation+4*grid(:,5)+2*(grid(:,4)>0)+(grid(:,3)==1);
    orientation=ones(192,1);
    for g=0:15
        rows=find(key==g & ~orders);
        assert(numel(rows)==6);
        orientation(rows(randperm(layout,6,3)))=-1;
    end
    for k=1:192
        s=RandStream('mt19937ar','Seed',seeds(k));
        q=0.06*(rand(s)-0.5);
        initial(k)=q;
        signAfter=grid(k,4);
        n=pre(k);
        if grid(k,5)
            center=0.51+0.06*rand(s);
            spread=0.06+0.03*rand(s);
            shift=0.05+0.02*rand(s);
            held=0.63+0.13*rand(s);
        else
            center=0.047+0.008*rand(s);
            spread=0.010+0.009*rand(s);
            shift=0.009+0.006*rand(s);
            held=0.044+0.020*rand(s);
        end
        % Stratified random levels in (-1,1). Different permutations,
        % including both endpoints. Never assign a fixed level to A or B.
        levels=center+spread*(2*((0:n-1)'+rand(s,n,1))/n-1);
        a=randperm(s,n);
        b=randperm(s,n);
        while any(a==b)
            b=randperm(s,n);
        end
        pulse=[levels(a) levels(b)];
        if ~orders(k)
            % Only interior levels shift the mean. Waveform endpoints
            % have the same marginal construction for both contrasts.
            shape=sin(pi*(0:n-1)'/(n-1)).^2;
            shape([1 end])=0;
            pulse=pulse+orientation(k)*shift*shape*[1 -1];
        end
        first=cuts(k)-tail(k)-n;
        cols=[2*k-1 2*k];
        d.command(1:first-1,cols)=q;
        d.command(first:first+n-1,cols)=q-signAfter*pulse;
        d.command(first+n:cuts(k)-1,cols)=q-signAfter*held;
        % Two smooth tones with independently varied phases and speeds.
        w=2*pi*([0.33 0.66]+[0.20 0.29].*rand(s,1,2));
        v=[0.14 0.06]+[0.13 0.09].*rand(s,1,2);
        phi=1.1*(rand(s,1,2)-0.5);
        time=(clock(cuts(k):end)-clock(cuts(k)))*0.001;
        y=q+signAfter*((sin(time*w+phi)-sin(phi))*(v./w)');
        d.command(cuts(k):end,cols)=[y y];
    end
    p=repelem((1:192)',2);
    pair_id=pair(p);
    split=folds(p);
    member=repmat(["A";"B"],192,1);
    trace_id=pair_id+"_"+member;
    seed=seeds(p);
    q0=initial(p);
    ratio=grid(p,3);
    cut=cuts(p);
    duration=pre(p);
    common=tail(p);
    reversal_sign=grid(p,4);
    strong=logical(grid(p,5));
    order_only=orders(p);
    d.meta=table(trace_id,pair_id,split,member,seed,q0,ratio,cut,duration, ...
        common,reversal_sign,strong,order_only);
end
