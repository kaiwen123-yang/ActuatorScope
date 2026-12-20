function [inputs,key] = p19_inputs(folder,view)
%P19_INPUTS Read only public-side synthetic measurements. No labels are read.
% rx = [sent_command,angle,backward_speed,age_s,missing,iq,quantum,known].
% key is a grouping index, not a feature. No source time is inferred.
arguments
    folder (1,1) string
    view (1,1) string = "rotor"
end
index = find(["rotor","clock","direct","fine","slow"] == view);
assert(isscalar(index),"Unknown sensor view.")
d = load(fullfile(folder,"inputs.mat"),"key","u","plan","gain","ref","counts","fresh","age");
key = d.key;
n = size(key,1);
assert(isequal(size(d.counts),[n 5 240 2]) && isequal(size(d.fresh),[n 5 240]))
quant = deg2rad([.1/6 .1/6 .1 .01 .1/6]);
valid = reshape(d.fresh(:,index,:),n,240) == 1;
age = .001*double(reshape(d.age(:,index,:),n,240));
angle = quant(index)*double(reshape(d.counts(:,index,:,1),n,240));
iq = .01*double(reshape(d.counts(:,index,:,2),n,240));
% Before the first observation, the initial command is the designated placeholder.
prev = d.u(:,1);
current = zeros(n,1);
for j=1:240
    hit = valid(:,j);
    prev(hit) = angle(hit,j);
    current(hit) = iq(hit,j);
    angle(:,j) = prev;
    iq(:,j) = current;
end
velocity = [zeros(n,1),1000*diff(angle,1,2)];
rx = cat(3,d.u,angle,velocity,age,double(~valid),iq, ...
    repmat(quant(index),n,240),repmat(double(index==2),n,240));
assert(all(isfinite(rx),"all") && ~any(valid(:,1:3),"all"))
inputs = struct("rx",rx,"plan",d.plan,"gain",d.gain,"ref",d.ref);
if ismember("feedback_step",string(who('-file',fullfile(folder,"inputs.mat"))))
    setting = load(fullfile(folder,"inputs.mat"),"feedback_step");
    inputs.feedback_step = setting.feedback_step;
else
    inputs.feedback_step = 0;
end
end
