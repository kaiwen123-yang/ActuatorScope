% AS-007J. Check only development requests, no plant, outcomes or file I/O.
verifyJitter();

function verifyJitter()
    before=rng;
    d=ascope.jitter_design();
    assert(isequal(d,ascope.jitter_design()) && isequal(before,rng));
    m=d.meta;
    cmd=d.command;
    assert(isequal(d.t,(0:2000)'*0.001) && isequal(size(cmd),[2001 384]) && ...
        isa(cmd,'double') && all(isfinite(cmd),'all') && max(abs(cmd),[],'all')<0.8);
    assert(isequal(size(m),[384 13]) && isequal(string(m.Properties.VariableNames), ...
        ["trace_id","pair_id","split","member","seed","q0","ratio","cut", ...
        "duration","common","reversal_sign","strong","order_only"]));
    assert(isstring(m{:,1:4}) && isa(m{:,5:11},'double') && ...
        all(isfinite(m{:,5:11}),'all') && islogical(m{:,12:13}));
    assert(all(m.member(1:2:end)=="A") && all(m.member(2:2:end)=="B"));
    paired=[2 3 5:13];
    assert(isequal(m(1:2:end,paired),m(2:2:end,paired)));
    assert(numel(unique(m.trace_id))==384 && all(m.trace_id==m.pair_id+"_"+m.member));
    a=m(1:2:end,:);
    assert(isequal(a.split,[repmat("train",96,1);repmat("val",96,1)]));
    for name=["pair_id","seed","cut","q0"]
        assert(numel(unique(a.(name)))==192,'Repeated pair key or state.');
    end
    assert(all(a.cut==fix(a.cut) & a.cut>=801 & a.cut<=1301 & abs(a.q0)<0.03));
    [dur,holdTicks,loadRatio,sgn,strength]=ndgrid([4 8 16 24],[6 10 14], ...
        [0.5 1],[-1 1],[0 1]);
    target=sortrows([dur(:) holdTicks(:) loadRatio(:) sgn(:) strength(:)]);
    grid=[a.duration a.common a.ratio a.reversal_sign a.strong];
    [trainCells,it]=sortrows(grid(1:96,:));
    [valCells,iv]=sortrows(grid(97:end,:));
    assert(isequal(trainCells,target) && isequal(valCells,target));
    assert(all(a.order_only(it)~=a.order_only(96+iv)));

    % Check actual differing intervals and recover contrast from waveforms.
    delta=zeros(192,1);
    ends=zeros(192,2);
    tail=zeros(192,201);
    for k=1:192
        cols=2*k-1:2*k;
        n=a.duration(k);
        c=a.cut(k);
        h=a.common(k);
        lo=c-h-n;
        hi=c-h-1;
        s=a.reversal_sign(k);
        q=a.q0(k);
        assert(all(cmd(1:lo-1,cols)==q,'all'));
        pulse=s*(q-cmd(lo:hi,cols));
        assert(all(pulse(:,1)~=pulse(:,2)) && all(pulse>0,'all'));
        held=cmd(hi+1:c-1,cols);
        assert(size(held,1)==h && all(held==held(1),'all'));
        assert(all(cmd(c:end,cols(1))==cmd(c:end,cols(2))) && all(cmd(c,cols)==q));
        assert(all(s*diff(cmd(c-1:c+1,cols))>0,'all'));
        tail(k,:)=s*(cmd(c:c+200,cols(1))-q)';
        assert(all(diff(tail(k,:))>0) && min(tail(k,:))==0);
        preload=s*(q-held(1));
        if a.strong(k)
            assert(preload>=0.63 && preload<=0.76 && ...
                all(pulse>=0.35 & pulse<=0.73,'all'));
        else
            assert(preload>=0.044 && preload<=0.064 && ...
                all(pulse>=0.013 & pulse<=0.089,'all'));
        end
        delta(k)=mean(pulse(:,1)-pulse(:,2));
        ends(k,:)=sign(pulse([1 end],1)-pulse([1 end],2))';
        sameLevels=isequal(sort(pulse(:,1)),sort(pulse(:,2)));
        assert(sameLevels==a.order_only(k));
        if sameLevels
            assert(abs(delta(k))<1e-12);
        else
            assert(abs(delta(k))>0.006);
        end
    end
    assert(size(unique(tail,'rows'),1)==192);
    for fold=["train","val"]
        for strength=[false true]
            for order=[false true]
                pick=a.split==fold & a.strong==strength & a.order_only==order;
                assert(nnz(pick)==24 && all(sum(ends(pick,:)>0,1)>0) && ...
                    all(sum(ends(pick,:)<0,1)>0));
                for r=[0.5 1]
                    for s=[-1 1]
                        use=pick & a.ratio==r & a.reversal_sign==s;
                        assert(nnz(use)==6);
                        if ~order
                            assert(nnz(delta(use)>0)==3 && nnz(delta(use)<0)==3);
                        end
                    end
                end
            end
        end
    end
    fprintf('AS-007J: 96 train + 96 validation pairs, 384 development traces.\n');
    fprintf('Each fold: 48 order-only pairs + 48 mixed pairs. 192 unique cut rows, seeds, initial angles and centered futures.\n');
    fprintf('Largest equal-level mean gap: %.3g rad. Smallest mixed mean gap: %.5g rad.\n', ...
        max(abs(delta(a.order_only))),min(abs(delta(~a.order_only))));
    fprintf('A larger on first / last differing tick: %d / %d of 192 pairs.\n', ...
        nnz(ends(:,1)>0),nnz(ends(:,2)>0));
end
