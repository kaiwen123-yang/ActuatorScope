function [commands,m]=replay_inputs(root)
    manifest=readtable(fullfile(root,'results','continuous_manifest.csv'),'TextType','string');
    m=manifest(manifest.split=="val",:);
    assert(height(m)==384 && isequal(m.local_column,(1:384)'));
    d=ascope.jitter_design("c3");
    % Restore double-precision parameters from their generator, not CSV rounding.
    g=RandStream('mt19937ar','Seed',727303);
    ratio=.52+.46*rand(g,96,1);
    hz=140+140*rand(g,96,1);
    v=.35+.65*rand(g,96,1);
    freq=.55+.8*rand(g,96,1);
    direction=2*(rand(g,96,1)>.5)-1;
    commands=zeros(801,384);
    for j=1:384
        i=mod(j-1,192)+1;
        parent=ceil(i/2);
        m.ratio(j)=ratio(parent); m.hz(j)=hz(parent);
        m.q0(j)=d.meta.q0(i);
        commands(:,j)=d.command(d.meta.cut(i)+(-600:200),i);
        if j>192
            n=601-m.duration(j)-m.common(j);
            dt=((1:n-1)'-n)*.001; w=2*pi*freq(parent);
            ramp=min(1,max(0,((1:n-1)'-1)/120));
            commands(1:n-1,j)=m.q0(j)+direction(parent)*v(parent)/w* ...
                sin(w*dt).*(.5-.5*cos(pi*ramp));
        end
    end
    assert(isequal(ascope.wavehash(reshape(single(commands),801,1,[])),m.command_sha256))
end
