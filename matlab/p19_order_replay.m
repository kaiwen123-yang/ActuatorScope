function stats = p19_order_replay(root)
%P19_ORDER_REPLAY Isolate mechanical order under the same simulated forcing.
% Offline development set only. No estimator receives these future currents.
% Each model is linear, engaged, with drive-side viscous friction only.
% Use the same reconstructed 1 ms drive torque and signed external load.
stats = table();
for offset=0:32:224
    folder = fullfile(root,"dev",sprintf('%04d',offset));
    d = load(fullfile(folder,"labels.mat"),"h","y","terminal","cut","params", ...
        "external","key","mech","category","rksteps");
    assert(d.rksteps==64 && all(d.key(:,1)==19122002))
    rows = cell(32,1);
    for parent=1:32
        idx = (parent-1)*8+(1:8);
        first = idx(1);
        JL = d.params(first,5);
        k = d.mech(first,1);
        c = d.mech(first,2);
        assert(all(d.params(idx,5)==JL) && all(d.mech(idx,1)==k) && all(d.mech(idx,2)==c))
        hi = reshape(d.h(idx,:,3),8,240);
        history = repmat(hi,7,1);
        future = reshape(d.y(idx,:,:,3),56,200);
        assert(isequal(future(:,1),repmat(d.cut(idx,5),7,1)))
        current = [history,future,reshape(d.terminal(idx,:,5),56,1)];
        motor = .5994*(current(:,1:440)+current(:,2:441))/2;
        loadNm = repmat(d.external(idx,:),7,1);
        [q2,t2] = replay(motor,loadNm,JL,k,c,2,0);
        model = ["rigid";"three10";"three30"];
        order = [1,3,3];
        alpha = [0,.10,.30];
        values = zeros(3,4);
        for j=1:3
            [q,tau] = replay(motor,loadNm,JL,k,c,order(j),alpha(j));
            % One scalar per parent, pooling the same 56 forcing traces.
            values(j,:) = [1000*sqrt(mean((q-q2).^2,"all")), ...
                sqrt(mean((tau-t2).^2,"all")),1000*max(abs(q-q2),[],"all"), ...
                max(abs(tau-t2),[],"all")];
        end
        meta = repmat([double(d.key(first,2)),double(d.category(first,1)),JL,k,c],3,1);
        rows{parent} = [table(model),array2table([meta values], ...
            'VariableNames',{'parent','task','JL','stiffness','damping', ...
            'dq_rms_mrad','dtau_rms_Nm','dq_peak_mrad','dtau_peak_Nm'})];
    end
    stats = [stats;vertcat(rows{:})]; %#ok<AGROW>
end
assert(height(stats)==768 && all(isfinite(stats{:,2:end}),'all'))
end

function [q,tau] = replay(motor,loadNm,JL,k,c,n,alpha)
J = .0008766;
switch n
    case 1
        mass = J+JL;
    case 2
        mass = [J,JL];
    case 3
        mass = [(1-alpha)*J,alpha*J,JL];
end
assert(abs(sum(mass)-J-JL)<1e-14)
M = diag(mass);
links = diff(eye(n),1,1);
K = (n-1)*k*(links.'*links);
C = (n-1)*c*(links.'*links);
C(1,1) = C(1,1)+.012;
actuation = zeros(n,2);
actuation(1,1) = 1;
actuation(end,2) = -1;
A = [zeros(n),eye(n);-(M\K),-(M\C)];
B = [zeros(n,2);M\actuation];
% Exact zero-order hold for the two prescribed torque inputs.
step = expm(.001*[A,B;zeros(2,2*n+2)]);
F = step(1:2*n,1:2*n);
G = step(1:2*n,2*n+1:end);
state = zeros(2*n,size(motor,1));
q = zeros(200,size(motor,1));
tau = q;
for i=1:440
    v0 = state(end,:);
    state = F*state+G*[motor(:,i),loadNm(:,i)].';
    if i>240
        q(i-240,:) = state(n,:);
        tau(i-240,:) = JL*(state(end,:)-v0)*1000+loadNm(:,i).';
    end
end
end
