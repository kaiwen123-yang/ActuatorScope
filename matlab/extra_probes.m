% AS-007X. Six independent development excitations, two virtual loads.
% Reproduce with run('matlab/extra_probes.m'). No formal splits or hardware.
runProbes(fileparts(fileparts(mfilename('fullpath'))));

function runProbes(root)
    p=ascope.parameters();
    assert(p.revision=="ak60-sim-v1" && p.Ts==0.001 && p.sub==8 && p.thermal);
    raw=fullfile(root,'data','raw','probes_v1');
    report=fullfile(root,'results','extra_probes.csv');
    labels=["step","pulse_reversal","linear_chirp","multisine","slow_triangle","thermal_cycle"];
    visible=["t","command","q","w","stamp","age","repeat","i","temp"];
    internal=["i","a","v","q","w","bristle","temp","integ","applied", ...
        "raw","u","tau","fric","voltage","demand"];
    signals=cell(12,1);
    truth=cell(12,1);
    rows=cell(12,1);
    % Only the repeated thermal sequence requires the longer recording.
    for group=1:2
        if group==1
            ticks=(0:14000)';
            probes=1:5;
        else
            ticks=(0:38000)';
            probes=6;
        end
        t=ticks*p.Ts;
        probeIndex=repelem(probes,2);
        ratio=repmat([0.5 1],1,numel(probes));
        command=zeros(numel(t),numel(ratio));
        for j=1:2:numel(ratio)
            u=stimulus(ticks,probeIndex(j));
            command(:,j:j+1)=[u u];
        end
        y=ascope.rollout(p,command,ratio,zeros(size(ratio)));
        assert(isequal(sort(string(fieldnames(y))),sort(internal(:))));
        for j=1:numel(ratio)
            kind=probeIndex(j);
            k=2*kind-1+mod(j-1,2);
            id=compose("X%02d",k);
            % Share sensor errors and arrival clocks across the load pair.
            seed=717000+kind;
            source=[y.a(:,j) y.v(:,j) y.i(:,j) y.temp(:,j)];
            o=ascope.observe(t,source,seed,"nominal");
            u=command(:,j);
            x=single([t u o.q o.w o.stamp o.age o.repeat o.i o.temp]);
            z=zeros(numel(t),numel(internal),'single');
            for c=1:numel(internal)
                z(:,c)=single(y.(internal(c))(:,j));
            end
            assert(all(isfinite(x),'all') && all(isfinite(z),'all'));
            assert(all(o.stamp<=t) && all(diff(o.stamp)>=0));
            assert(all(u(ticks<1000)==0) && max(abs(u))>0.01 && max(abs(u))<=0.21);
            assert(max(abs(y.q(:,j)))>0.001 && max(abs(y.tau(:,j)))>1e-6);
            signals{k}=struct('id',id,'columns',visible,'wave',x);
            truth{k}=struct('id',id,'columns',internal,'wave',z);
            saturated=abs(y.raw(1:end-1,j))>p.uMax;
            if ismember(kind,[1 2 6])
                assert(any(saturated),'Expected clipping in the large-step probe.');
            end
            if kind==6
                assert(max(y.temp(:,j))>p.ambient+0.01 && ...
                    y.temp(end,j)<max(y.temp(:,j)),'No heating and recovery.');
            end
            q=y.q(:,j); tau=y.tau(:,j);
            rows{k}=table(id,labels(kind),ratio(j),seed,t(end),numel(t), ...
                max(abs(u)),sqrt(mean((q-u).^2)),max(abs(q)),max(abs(tau)), ...
                sqrt(mean(y.i(:,j).^2)),nnz(saturated),nnz(o.repeat), ...
                max(y.temp(:,j))-p.ambient,y.temp(end,j)-p.ambient, ...
                digest(x(:,1:2)),digest([x z]),'VariableNames', ...
                {'probe_id','kind','load_ratio','sensor_seed','duration_s','samples', ...
                'peak_command_rad','load_tracking_rmse_rad','peak_load_position_rad', ...
                'peak_shaft_torque_Nm','current_rms_A','clipped_intervals','repeated_packets', ...
                'peak_rise_C','final_rise_C','command_sha256','waveform_sha256'});
        end
    end
    stats=vertcat(rows{:});
    assert(height(stats)==12 && numel(unique(stats.command_sha256))==6 && ...
        numel(unique(stats.waveform_sha256))==12);
    assert(all(stats.command_sha256(1:2:end)==stats.command_sha256(2:2:end)));
    assert(all(stats.load_ratio(1:2:end)==0.5 & stats.load_ratio(2:2:end)==1));
    for k=1:2:11
        assert(isequal(signals{k}.wave(:,[1 2 5:7]),signals{k+1}.wave(:,[1 2 5:7])));
        assert(~isequal(truth{k}.wave(:,4),truth{k+1}.wave(:,4)));
    end
    if isfile(report)
        prior=readtable(report,'TextType','string','VariableNamingRule','preserve');
        assert(isequal(stats.probe_id,prior.probe_id) && ...
            isequal(stats.command_sha256,prior.command_sha256) && ...
            isequal(stats.waveform_sha256,prior.waveform_sha256), ...
            'Prior waveform digest mismatch. Keep v1 and investigate the change.');
        fprintf('Matched all 12 prior command and complete waveform hashes.\n');
    end
    if ~isfolder(raw)
        mkdir(raw);
    end
    observations=fullfile(raw,'signals.mat');
    references=fullfile(raw,'truth.mat');
    if ~isfile(observations)
        save(observations,'signals','-v7');
    end
    if ~isfile(references)
        save(references,'truth','p','-v7');
    end
    observed=load(observations,'signals');
    evaluated=load(references,'truth','p');
    assert(isequal(observed.signals,signals) && isequal(evaluated.truth,truth) && ...
        isequal(evaluated.p,p),'Local probe files disagree with current simulation.');
    writetable(stats,report);
    fprintf('AS-007X: %d development probes, %d samples, 2 verified MAT files.\n', ...
        height(stats),sum(stats.samples));
    disp(stats(:,[1:3 8 10 12 14 15]));
end

function command=stimulus(ticks,kind)
    % All profiles start from a common one-second rest, without ramps.
    command=zeros(size(ticks));
    active=ticks>=1000 & ticks<13000;
    s=(ticks(active)-1000)*0.001;
    switch kind
        case 1
            command(ticks>=1000 & ticks<7000)=0.16;
        case 2
            command(ticks>=1000 & ticks<1100)=0.18;
            command(ticks>=1100 & ticks<1220)=-0.10;
        case 3
            % Linear instantaneous frequency 0.2 to 0.8 Hz, six cycles.
            command(active)=0.065*sin(2*pi*(0.2*s+0.025*s.^2));
        case 4
            % Four distinct DFT bins in 12 s. Fixed relative signs.
            command(active)=sin((2*pi/12)*s*[3 6 9 11])*[0.020;-0.022;0.025;-0.025];
        case 5
            % Three symmetric cycles between +/-0.02 rad, slope 0.02 rad/s.
            command(active)=0.02*(1-abs(mod(s+1,4)-2));
        case 6
            cycle=ticks>=1000 & ticks<33000;
            command(cycle)=0.20*(-1).^floor((ticks(cycle)-1000)/800);
        otherwise
            error('Unknown probe.');
    end
end

function hex=digest(wave)
    % Canonical little-endian float32 bytes in MATLAB column order.
    assert(isa(wave,'single'));
    [~,~,endian]=computer;
    if endian=='B'
        wave=swapbytes(wave);
    end
    md=java.security.MessageDigest.getInstance('SHA-256');
    md.update(typecast(wave(:),'int8'));
    bytes=typecast(md.digest(),'uint8');
    hex=lower(string(reshape(dec2hex(bytes,2).',1,[])));
end
