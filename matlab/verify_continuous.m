% Validate the new development data; no formal test data.
verifySet(fileparts(fileparts(mfilename('fullpath'))));
function verifySet(root)
    allIDs=strings(0,1); allPlans=allIDs;
    manifest=readtable(fullfile(root,'results','continuous_manifest.csv'),'TextType','string');
    for fold=["train","val"]
        dest=fullfile(root,'data','raw','continuous_v3',fold);
        s=load(fullfile(dest,'signals.mat'));
        z=load(fullfile(dest,'truth.mat'));
        m=z.meta;
        n=height(m);
        assert(n==384*(1+(fold=="train")));
        assert(isequal(size(s.past),[200 8 n],size(s.stress)));
        assert(isequal(size(s.plan),[200 n]) && isequal(size(z.truth),[200 3 n]));
        assert(isequal(m.local_column,(1:n)') && all(m.split==fold));
        assert(isempty(intersect(allIDs,m.parent_id)) && isempty(intersect(allPlans,m.plan_sha256)));
        allIDs=[allIDs;m.parent_id]; %#ok<AGROW>
        allPlans=[allPlans;m.plan_sha256]; %#ok<AGROW>
        idx=manifest(manifest.split==fold,:);
        assert(isequal(idx.trace_id,m.trace_id) && isequal(idx.parent_id,m.parent_id));
        for profile=["past","stress"]
            raw=s.(profile);
            assert(isequal(ascope.wavehash(raw),idx.(profile+"_sha256")));
            stamp=double(squeeze(raw(:,8,:)));
            ages=double(squeeze(raw(:,4,:)));
            replays=logical(squeeze(raw(:,5,:)));
            assert(all(diff(stamp)>=0,'all') && all(ages>=0,'all') && ...
                max(abs(stamp+ages-(400:599)'*.001),[],'all')<1e-6);
            assert(isequal(replays(2:end,:),diff(stamp)==0));
            assert(all(abs(raw(:,1,:)-s.past(:,1,:))<1e-7,'all'));
        end
        assert(isequal(ascope.wavehash(z.truth),idx.truth_sha256));
        assert(isequal(ascope.wavehash(reshape(s.plan,200,1,[])),idx.plan_sha256));
        assert(isequal(s.plan(:,1:2:end),s.plan(:,2:2:end)));
        assert(all(m.entry_w(~m.moving)==0) && all(abs(m.entry_w(m.moving))>.01));
        assert(all(m.ratio>.52 & m.ratio<.98 & m.hz>140 & m.hz<280));
        for id=unique(m.parent_id)'
            g=find(m.parent_id==id);
            assert(numel(g)==4 && numel(unique(m.pair_id(g)))==2 && ...
                nnz(m.moving(g))==2 && isscalar(unique(m.ratio(g))) && ...
                isscalar(unique(m.hz(g))) && isscalar(unique(m.plan_sha256(g))));
            assert(isequal(s.past(end-m.common(g(1))+1:end,1,g(1)), ...
                s.past(end-m.common(g(1))+1:end,1,g(2))));
        end
        fprintf('%s: %d parents, load %.4f to %.4f, Hz %.2f to %.2f, |moving velocity| %.4f to %.4f\n', ...
            fold,n/4,min(m.ratio),max(m.ratio),min(m.hz),max(m.hz), ...
            min(abs(m.entry_w(m.moving))),max(abs(m.entry_w(m.moving))));
    end
    assert(numel(unique(allIDs))==288 && height(manifest)==1152);
end
