function T=p20_refine(root,work)
%P20_REFINE Recompute all seven branches for each flagged history at 128 steps.
% Preserve original outcomes; these extra runs do not replace labels.
names=["L0","L1","L2","L3a","L3b","L4a","L4b","L4c"];
records=cell(8*8*256*7,1);
used=0;
for first=0:32:224
    folder=fullfile(root,"dev",sprintf('%04d',first));
    d=load(fullfile(folder,"inputs.mat"),"u","ref","key","plan","gain");
    b=load(fullfile(folder,"labels.mat"),"params","mech","external");
    for model=names
        name=sprintf('%s_%04d.mat',model,first);
        x=load(fullfile(work,"rk32",name),"trace","prices");
        y=load(fullfile(work,"rk64",name),"trace","prices");
        errors=reshape(sqrt(mean((x.trace-y.trace).^2,3)),256,7,3);
        [~,a]=min(x.prices,[],2);
        [~,c]=min(y.prices,[],2);
        flag=errors(:,:,1)>.0001 | errors(:,:,2)>.01 | errors(:,:,3)>.01;
        rows=find(any(flag,2) | a~=c);
        if isempty(rows)
            continue
        end
        cfg=p20_config(model,128);
        n=numel(rows);
        cut=p20_sim(cfg,b.params(rows,:),b.mech(rows,:),d.u(rows,:),zeros(n,1),b.external(rows,1:240));
        take=repmat(rows,7,1);
        [~,tr]=p20_sim(cfg,b.params(take,:),b.mech(take,:),reshape(d.plan(rows,:,:),7*n,200), ...
            reshape(d.gain(rows,:),7*n,1),b.external(take,241:end),repmat(cut,7,1));
        new=reshape(tr(:,:,1:3),n,7,200,3);
        e=reshape(sqrt(mean((new-y.trace(rows,:,:,:)).^2,3)),n,7,3);
        score=sqrt(mean((new(:,:,:,1)-reshape(d.ref(rows,:),n,1,200)).^2,3))*1000;
        [best,pick]=min(score,[],2);
        for j=1:n
            i=rows(j);
            for action=1:7
                v=[double(d.key(i,2:4)),action-1,flag(i,action), ...
                    errors(i,action,1)*1000,errors(i,action,2),errors(i,action,3), ...
                    e(j,action,1)*1000,e(j,action,2),e(j,action,3), ...
                    a(i)-1,c(i)-1,pick(j)-1,score(j,c(i))-best(j)];
                used=used+1;
                records{used,1}=[table(model),array2table(v,'VariableNames', ...
                    {'parent','history','drive','action','flag','q32_64_mrad','i32_64_A', ...
                    'shaft32_64_Nm','q64_128_mrad','i64_128_A','shaft64_128_Nm', ...
                    'pick32','pick64','pick128','regret_mrad'})];
            end
        end
    end
end
if used==0
    T=table();
else
    T=vertcat(records{1:used});
end
end
