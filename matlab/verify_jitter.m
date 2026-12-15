% AS-007Q: audit only the two J development sources and their A/B contrasts.
auditJitter(fileparts(fileparts(mfilename('fullpath'))));

function auditJitter(root)
    out=fullfile(root,'results');
    m=readtable(fullfile(out,'jitter_manifest.csv'),'TextType','string', ...
        'VariableNamingRule','preserve');
    d=ascope.jitter_design();
    p=ascope.parameters();
    assert(height(m)==768 && p.delay==1 && p.Ts==0.001);
    assert(numel(unique(m.command_sha256))==384 && numel(unique(m.truth_sha256))==768);
    assert(numel(unique(m.signals_sha256))==768);
    chunks=cell(4,1);
    k=0;
    for source=["ideal","sampled"]
        for split=["train","val"]
            k=k+1;
            q=m(m.source==source & m.split==split,:);
            mask=d.meta.split==split;
            g=d.meta(mask,:);
            assert(height(q)==192 && isequal(q.local_column,(1:192)'));
            assert(all(q.sub==8+8*(source=="sampled")) && all(q.obs_seed==4000000+q.seed));
            assert(isequal(q{:,1:4},g{:,1:4}) && max(abs(q.q0-g.q0))<1e-14);
            assert(isequal(q.seed,g.seed) && isequal(q{:,7:11},g{:,7:11}));
            assert(isequal(double(q{:,12:13}),double(g{:,12:13})));
            % Paths are restricted to four explicitly enumerated development blocks.
            dirName=fullfile(root,'data','raw','jitter_v2',source,split);
            x=load(fullfile(dirName,'signals.mat'));
            z=load(fullfile(dirName,'truth.mat'));
            assert(isequal(x.t,d.t,z.t) && isequal(size(x.signals),[2001 8 192]) && ...
                isequal(size(z.truth),[2001 15 192]));
            assert(isequal(x.obsFields,["command","angle","speed","age","repeat","i","temp","stamp"]));
            assert(isequal(z.targetFields,["q","w","tau","a","v","i","temp","integ", ...
                "applied","raw","u","demand","voltage","fric","bristle"]));
            assert(isequal(squeeze(x.signals(:,1,:)),single(d.command(:,mask))));
            assert(isequal(ascope.wavehash(x.signals(:,1,:)),q.command_sha256));
            assert(isequal(ascope.wavehash(x.signals),q.signals_sha256));
            assert(isequal(ascope.wavehash(z.truth),q.truth_sha256));
            assert(isequal(z.truth(2:end,9,:),x.signals(1:end-1,1,:)));
            limit=single(p.uMax);
            assert(isequal(z.truth(:,11,:),max(-limit,min(limit,z.truth(:,10,:)))));
            chunks{k}=auditPairs(g,x.signals,z.truth,p);
            chunks{k}=addvars(chunks{k},repmat(source,96,1),'Before',1,'NewVariableNames','source');
        end
    end
    pairs=vertcat(chunks{:});
    assert(height(pairs)==384 && numel(unique(pairs.pair_id))==192);
    assert(isequal(pairs.pair_id(1:192),pairs.pair_id(193:384)));
    assert(all(~pairs.same10_basic | pairs.same_common_basic | pairs.common>10));
    assert(all(~pairs.same10_enhanced | pairs.same10_basic));
    assert(all(~pairs.same_common_enhanced | pairs.same_common_basic));
    assert(~any(pairs.same10_basic(pairs.common<10)));
    groups=summarizeJitter(pairs);
    assert(height(groups)==108 && all(groups.pairs>0));
    writetable(pairs,fullfile(out,'jitter_audit_pairs.csv'));
    writetable(groups,fullfile(out,'jitter_audit.csv'));
    fprintf('AS-007Q: matched 768 x 3 hashes, 768 x 4 x 2 masked feature windows.\n');
    fprintf('384 pair records, 192 command pairs, 108 overlapping summaries.\n');
    disp(groups(groups.common_group=="all" & groups.contrast=="all", ...
        ["source","split","strength","pairs","same10_basic","same10_enhanced", ...
        "same_common_enhanced","both_clip","q_rms_median","tau_rms_median","q_floor_all"]));
end

function rows=auditPairs(g,signals,truth,p)
    rows=g(1:2:end,["split","pair_id","ratio","cut","duration","common", ...
        "reversal_sign","strong","order_only"]);
    n=height(rows);
    names=["same10_basic","same10_enhanced","same_common_basic","same_common_enhanced", ...
        "same10_feedback","same_common_mech","both_clip","both_simultaneous", ...
        "both_full_diff","both_full_preload","same_preload_u","same_levels"];
    bits=false(n,numel(names));
    delta=zeros(n,7);
    for k=1:n
        c=rows.cut(k); h=rows.common(k); len=rows.duration(k);
        X=signals(:,:,2*k-1:2*k);
        Y=truth(:,:,2*k-1:2*k);
        diffRows=c-h-len:c-h-1;
        assert(isequal(X(c-h:end,1,1),X(c-h:end,1,2)));
        assert(all(X(diffRows,1,1)~=X(diffRows,1,2)));
        assert(isequal(X(:,[4 5 8],1),X(:,[4 5 8],2)));
        levels=double(squeeze(X(diffRows,1,:)));
        bits(k,12)=isequal(sort(levels(:,1)),sort(levels(:,2)));
        assert(bits(k,12)==rows.order_only(k));
        for lenPast=[10 h 50 200]
            for enhanced=[false true]
                [hist,known]=ascope.window(X,c,lenPast,200,enhanced);
                keep=c-lenPast:c-1;
                channels=1:5+2*enhanced;
                assert(isequal(hist,X(keep,channels,:)) && isequal(known,X(c:c+199,1,:)));
                assert(isequal(known(:,:,1),known(:,:,2)));
                masked=nan(size(X),'single');
                masked(keep,channels,:)=X(keep,channels,:);
                masked(c:c+199,1,:)=X(c:c+199,1,:);
                [past,plan]=ascope.window(masked,c,lenPast,200,enhanced);
                assert(isequal(hist,past) && isequal(known,plan),'Feature boundary violation.');
                match=isequal(hist(:,:,1),hist(:,:,2));
                if lenPast==10
                    bits(k,1+enhanced)=match;
                    if enhanced
                        bits(k,5)=isequal(hist(:,2:7,1),hist(:,2:7,2));
                    end
                end
                if lenPast==h
                    bits(k,3+enhanced)=match;
                end
                if lenPast>=50
                    assert(~match,'Long window does not expose the earlier commands.');
                end
            end
        end
        % Physical diagnostic on the same report stamps, not a feature.
        bits(k,6)=isequal(Y(c-h:c-1,1:7,1),Y(c-h:c-1,1:7,2));
        % One tick of command delay. The last pre-reversal command is applied
        % at report c. Check the distinct portion and the entire preload.
        pre=(c-h-len:c-1)+p.delay;
        raw=abs(squeeze(Y(pre,10,:)));
        clipped=raw>single(p.uMax);
        diffClip=clipped(1:len,:);
        bits(k,7)=all(any(diffClip,1));
        bits(k,8)=any(all(diffClip,2));
        bits(k,9)=all(diffClip,'all');
        bits(k,10)=all(clipped,'all');
        bits(k,11)=isequal(Y(pre,11,1),Y(pre,11,2));
        future=c+(1:200);
        distance=double(Y(future,[1 3],1))-double(Y(future,[1 3],2));
        delta(k,:)=[abs(mean(levels(:,1)-levels(:,2))),sum(diffClip,1), ...
            abs(double(Y(c,8,1))-double(Y(c,8,2))), ...
            sqrt(mean(distance.^2,1)),max(abs(double(X(c-h:c-1,2,1))-double(X(c-h:c-1,2,2))))];
    end
    measures=["mean_preload_gap","clipped_A","clipped_B","integrator_gap_at_cut", ...
        "q_rms","tau_rms","max_common_sensor_angle_gap"];
    rows=[rows array2table(bits,'VariableNames',names) array2table(delta,'VariableNames',measures)];
    assert(all(rows.same10_basic(rows.common==10)==rows.same_common_basic(rows.common==10)));
    assert(all(rows.same10_enhanced==(rows.same10_feedback & rows.common>=10)));
    assert(all(rows.both_full_preload<=rows.both_full_diff & ...
        rows.both_full_diff<=rows.both_simultaneous & rows.both_simultaneous<=rows.both_clip));
    for feature=["basic","enhanced"]
        match=rows.("same10_"+feature);
        for unit=["q","tau"]
            bound=0.5*rows.(unit+"_rms");
            bound(~match)=NaN;
            rows.(unit+"_floor_"+feature)=bound;
        end
    end
end

function stats=summarizeJitter(r)
    tables=cell(108,1);
    at=0;
    for src=["ideal","sampled"]
        for fold=["train","val"]
            for level=["all","strong","weak"]
                for style=["all","order","mixed"]
                    for common=["all","6","10plus"]
                        idx=r.source==src & r.split==fold & ...
                            (level=="all" | r.strong==(level=="strong")) & ...
                            (style=="all" | r.order_only==(style=="order")) & ...
                            (common=="all" | (r.common==6)==(common=="6"));
                        g=r(idx,:);
                        count=height(g);
                        assert(count>0);
                        at=at+1;
                        row=table(src,fold,level,style,common,count,'VariableNames', ...
                            {'source','split','strength','contrast','common_group','pairs'});
                        counters=["same10_basic","same10_enhanced","same_common_basic", ...
                            "same_common_enhanced","same10_feedback","same_common_mech", ...
                            "both_clip","both_simultaneous","both_full_diff","both_full_preload","same_preload_u"];
                        for col=counters
                            row.(col)=nnz(g.(col));
                        end
                        row.median_integrator_gap=median(g.integrator_gap_at_cut);
                        for unit=["q","tau"]
                            v=g.(unit+"_rms");
                            row.(unit+"_rms_median")=median(v);
                            row.(unit+"_rms_mean")=mean(v);
                            row.(unit+"_rms_max")=max(v);
                            row.(unit+"_floor_basic")=mean(g.(unit+"_floor_basic"),'omitnan');
                            row.(unit+"_floor_enhanced")=mean(g.(unit+"_floor_enhanced"),'omitnan');
                            row.(unit+"_floor_all")=0.5*mean(v.*g.same10_basic);
                            row.(unit+"_floor_all_enhanced")=0.5*mean(v.*g.same10_enhanced);
                        end
                        tables{at}=row;
                    end
                end
            end
        end
    end
    stats=vertcat(tables{:});
end
