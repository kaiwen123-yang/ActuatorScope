function [o,info]=observe(t,y,seed,mode)
%OBSERVE Causal simulated sensor packets for one 1 ms log or any prefix.
% y = [rotor q/N (rad), w/N (ignored), equivalent i (A), thermal proxy (degC)].
% Timing, scales and quantizers are virtual. See experiments/phase1/sensors.md.
    validateattributes(t,{'double'},{'column','real','finite','nonempty'});
    n=numel(t);
    assert(all(abs(diff(t)-0.001)<1e-10),'Expected a 1 ms reporting grid.');
    validateattributes(y,{'double'},{'real','size',[n 4]});
    validateattributes(seed,{'numeric'},{'scalar','real','integer','>=',0,'<=',2^32-1});
    values=y(:,[1 3 4]);
    assert(all(isfinite(values),'all'),'Expected finite position, current and temperature.');
    if isnumeric(mode)
        validateattributes(mode,{'numeric'},{'scalar','real','finite'});
        sigma=double(mode);
        assert(ismember(sigma,[0 1e-4 1e-3 5e-3]),'Unknown pure noise level.');
        profile="noise_only";
    else
        assert((ischar(mode) && isrow(mode)) || (isstring(mode) && isscalar(mode)));
        profile=string(mode);
        sigma=0;
    end
    scales=[0.25 5 20];
    quantum=zeros(1,3);
    base=0; jitter=0; loss=0; rho=0; burst=0; start=0;
    switch profile
        case {"clean","noise_only"}
            assert(profile=="clean" || isnumeric(mode),'Use a scalar for noise only.');
        case {"nominal","stress"}
            quantum=[1e-4 0.01 0.1];
            if profile=="nominal"
                base=1; jitter=0.01; loss=0.005; sigma=1e-4;
            else
                base=5; jitter=0.10; loss=0.02; sigma=1e-3; rho=0.9; burst=12;
            end
        otherwise
            error('ascope:observe:mode','Unknown observation mode.');
    end

    % Draw one triplet per source sample, never per repeated reception.
    % Independent substreams and column-major draws preserve exact prefixes.
    stream=RandStream('mrg32k3a','Seed',double(seed));
    if sigma>0
        z=randn(stream,3,n).';
        if rho>0
            z(2:end,:)=sqrt(1-rho^2)*z(2:end,:);
            z=filter(1,[1 -rho],z,[],1);
        end
        values=values+z.*(sigma*scales);
    end
    if base>0
        values=round(values./quantum).*quantum;
    end
    k=(1:n)';
    src=k;
    if base>0
        stream.Substream=2;
        if burst>0
            start=randi(stream,[100 850]);
        end
        draws=rand(stream,2,n).';
        delay=base-(draws(:,1)<jitter)+(draws(:,1)>=1-jitter);
        arrival=k+delay;
        lost=draws(:,2)<loss | mod(k-1-start,1000)<burst;
        % A synchronized initial sample primes the receiver at the log origin.
        arrival(1)=1;
        lost(1)=false;
        delivered=~lost & arrival<=n;
        % Latest stamp wins, both for collisions and for late stale packets.
        src=cummax(accumarray(arrival(delivered),k(delivered),[n 1],@max,0));
    end
    assert(all(src<=k & src>=1) && all(diff(src)>=0),'Invalid source clock.');
    o.q=values(src,1);
    o.i=values(src,2);
    o.temp=values(src,3);
    o.stamp=t(src);
    o.age=t-o.stamp;
    o.repeat=[false;diff(src)==0];
    fresh=~o.repeat;
    slope=[0;diff(o.q(fresh))./diff(o.stamp(fresh))];
    o.w=slope(cumsum(fresh));
    o.w=o.w(:);
    info=struct('profile',profile,'seed',double(seed),'scales',scales, ...
        'sigma',sigma,'quantum',quantum,'rho',rho,'base_ticks',base, ...
        'jitter_each',jitter,'loss_probability',loss,'burst_ticks',burst, ...
        'burst_start_tick',start,'repeat_count',nnz(o.repeat),'max_age_s',max(o.age));
end
