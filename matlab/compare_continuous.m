% Development comparisons. Resample parent designs, not repeated noise views.
compareDev(fileparts(fileparts(mfilename('fullpath'))));

function compareDev(root)
    folder=fullfile(root,'results');
    panel=readtable(fullfile(folder,'multiscale_pairs.csv'),'TextType','string');
    kernel=readtable(fullfile(folder,'current_robust_pairs.csv'),'TextType','string');
    out=table();
    r=RandStream('mt19937ar','Seed',12092026);
    draw=randi(r,96,96,5000);
    for setting=["nominal","stress"]
        for target=["angle_rad","torque_Nm"]
            a=panel(panel.profile==setting & panel.target==target,:);
            b=kernel(kernel.profile==setting & kernel.target==target,:);
            observed=zeros(96,6);
            names=["short","short_i","multiscale","multiscale_i","kernel","kernel_i"];
            parents=unique(a.parent_id);
            assert(isequal(parents,unique(b.parent_id)) && numel(parents)==96);
            for k=1:6
                if k<=4
                    mask=a.history==(50+150*(k>2)) & a.current==(mod(k,2)==0);
                    v=a(mask,:);
                    assert(height(v)==192*3 && numel(unique(v.seed))==3);
                else
                    flag="base";
                    if k==6, flag="full"; end
                    v=b(b.features==flag,:);
                    assert(height(v)==192);
                end
                [ix,ids]=findgroups(v.parent_id);
                assert(isequal(ids,parents) && all(accumarray(ix,1)==height(v)/96));
                observed(:,k)=splitapply(@mean,v.rmse200,ix);
            end
            contrasts=[3 1;4 2;2 1;4 3;6 5;4 6;1 5];
            for p=1:size(contrasts,1)
                i=contrasts(p,1); j=contrasts(p,2);
                delta=observed(:,i)-observed(:,j);
                dist=sort(mean(delta(draw),1));
                row=table(setting,target,names(i),names(j),mean(observed(:,i)), ...
                    mean(observed(:,j)),mean(delta),nnz(delta<0),numel(delta),dist(125),dist(4875), ...
                    'VariableNames',{'profile','target','first','reference','mean_first', ...
                    'mean_reference','change','wins','parents','p025','p975'});
                out=[out;row]; %#ok<AGROW>
            end
        end
    end
    assert(height(out)==28)
    disp(out(out.profile=="nominal" & out.target=="angle_rad",:))
    writetable(out,fullfile(folder,'continuous_contrasts.csv'));
end
