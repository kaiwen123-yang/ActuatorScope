function T = p20_test()
%P20_TEST Synthetic invariants for each tier. No hardware dependencies.
names=["L0","L1","L2","L3a","L3b","L4a","L4b","L4c"];
p=[28,.65,85,2.835,.006,210,.0006,3,1,0,.45,12,5000,0,.04,1];
b=[160,.28,0,.25]; empty=zeros(1,120);
target=empty; target(6:50)=.22; target(51:100)=-.13;
rows=cell(8,1);
for j=1:numel(names)
    model=names(j);
    c=p20_config(model,32);
    [s,zero]=p20_sim(c,p,b,empty,0,empty);
    assert(all(s==0,"all") && all(zero==0,"all"))
    [~,yp,d]=p20_sim(c,p,b,target,0,empty);
    [~,yn]=p20_sim(c,p,b,-target,0,empty);
    % Under direction reversal, omega and Iq flip. Id, heat and voltage norm are even.
    signed=[1 2 3 5 6 7 10 11];
    even=[4 8 9];
    mirror=max(abs(yp(:,:,signed)+yn(:,:,signed)),[],"all");
    mirror=max(mirror,max(abs(yp(:,:,even)-yn(:,:,even)),[],"all"));
    assert(mirror<1e-10)
    assert(all(yp(:,1:8,1:7)==0,"all") && yp(1,9,1)>0)
    loads=empty; loads(1:7)=.1;
    [~,yl]=p20_sim(c,p,b,empty,0,loads);
    assert(yl(1,1,5)<0 && any(yl(1,2:end,2)~=0))
    [saved,first]=p20_sim(c,p,b,target(1:51),0,empty(1:51));
    [~,second]=p20_sim(c,p,b,target(52:end),0,empty(52:end),saved);
    assert(isequal(yp,cat(2,first,second)))
    other=target; other(71:end)=.29;
    [~,yu]=p20_sim(c,p,b,other,0,empty);
    assert(isequal(yu(:,1:70,:),yp(:,1:70,:)))
    assert(d(16)<1e-10 && d(17)<1e-10)
    if c.foc
        assert(d(15)<1e-5 && d(7)<=c.bus/sqrt(3)+1e-12)
        c.bus=4; % numerical stress at deliberately unrealistic bus
        [~,~,clipped]=p20_sim(c,p,b,target,0,empty);
        assert(clipped(10)>0 && clipped(7)<=4/sqrt(3)+1e-12)
    end
    result="PASS";
    rows{j}=[table(model,result),array2table([mirror,d(15:17)],'VariableNames', ...
        {'max_mirror','magnetic_J','momentum_Nms','load_Nms'})];
end
T=vertcat(rows{:});
% Reject invalid FIFO indexing before any state update.
c=p20_config("L4a",64);
p(14)=.1;
p(8)=0;
refused=false;
try
    p20_sim(c,p,b,empty,0,empty);
catch err
    refused=strcmp(err.identifier,'MATLAB:assertion:failed');
end
assert(refused)
end
