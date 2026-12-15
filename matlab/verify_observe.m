% Reproduce with run('matlab/verify_observe.m'). Synthetic data only.
verifyObservation();

function verifyObservation()
    before=rng;
    t=(0:6000)'*0.001;
    y=[0.08*sin(4*t), 0.32*cos(4*t), 1.8*sin(18*t), 23+0.25*t];
    seed=61006;
    modes={'clean','nominal','stress',0,1e-4,1e-3,5e-3};
    fields={'q','w','i','temp','age','repeat','stamp'};
    for k=1:numel(modes)
        mode=modes{k};
        [o,meta]=ascope.observe(t,y,seed,mode);
        [again,meta2]=ascope.observe(t,y,seed,mode);
        assert(isequal(o,again) && isequal(meta,meta2));
        assert(isequal(sort(fieldnames(o)),sort(fields(:))));
        for f=1:numel(fields)
            col=o.(fields{f});
            assert(isequal(size(col),size(t)) && all(isfinite(col)));
        end
        assert(islogical(o.repeat) && ~o.repeat(1) && o.w(1)==0);
        assert(isequal(o.repeat(2:end),diff(o.stamp)==0));
        assert(all(diff(o.stamp)>=0) && all(o.stamp<=t) && all(ismember(o.stamp,t)));
        assert(isequal(o.age,t-o.stamp) && all(o.age>=0));
        % A second implementation follows the receiver sequentially.
        for n=2:numel(t)
            if o.repeat(n)
                assert(o.q(n)==o.q(n-1) && o.i(n)==o.i(n-1) && ...
                    o.temp(n)==o.temp(n-1) && o.w(n)==o.w(n-1));
            else
                v=(o.q(n)-o.q(n-1))/(o.stamp(n)-o.stamp(n-1));
                assert(abs(o.w(n)-v)<1e-11);
            end
        end
        unused=y;
        unused(:,2)=1e6+t;
        assert(isequal(o,ascope.observe(t,unused,seed,mode)),'True velocity leaked.');
        for cut=[1 1001 2991 5999]
            alt=y;
            alt(cut+1:end,:)=17-3*alt(cut+1:end,:);
            changed=ascope.observe(t,alt,seed,mode);
            prefix=ascope.observe(t(1:cut),y(1:cut,:),seed,mode);
            for f=1:numel(fields)
                name=fields{f};
                assert(isequal(o.(name)(1:cut),changed.(name)(1:cut),prefix.(name)), ...
                    'Future or total record length affected the prefix.');
            end
        end
        if k==1
            clean=o;
            assert(isequal([o.q o.i o.temp],y(:,[1 3 4])) && isequal(o.stamp,t));
            assert(isequal(o.w,[0;diff(y(:,1))./diff(t)]));
        elseif k==2 || k==3
            a=[o.q o.i o.temp]./meta.quantum;
            assert(max(abs(a-round(a)),[],'all')<1e-9);
            assert(any(o.repeat) && ~isequal(o,ascope.observe(t,y,seed+1,mode)));
            if k==2
                assert(median(round(1000*o.age))==1 && mean(o.repeat)<0.1);
            else
                assert(median(round(1000*o.age))==5 && max(o.age)>0.012);
                % Colored source noise remains correlated on adjacent fresh packets.
                indices=1+round(1000*o.stamp);
                residual=o.q-y(indices,1);
                adjacent=diff(indices)==1;
                c=corrcoef(residual([adjacent;false]),residual([false;adjacent]));
                assert(c(1,2)>0.7);
            end
        elseif mode==0
            assert(isequal(o,clean));
        else
            assert(isequal(o.stamp,t) && ~any(o.repeat));
            noise=([o.q o.i o.temp]-y(:,[1 3 4]))./meta.scales;
            assert(all(abs(std(noise,0,1)/mode-1)<0.06));
        end
        fprintf('%s sigma=%g, repeats=%d, max age=%.0f ms\n', ...
            meta.profile,meta.sigma,meta.repeat_count,1000*meta.max_age_s);
    end
    assert(isequal(before,rng),'Global RNG state changed.');
    disp('PASS: 7 modes, 4 prefix cuts each, chronological packets and causal speed.');
end
