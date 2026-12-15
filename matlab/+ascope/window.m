function [past,planned] = window(signals,cut,history,horizon,enhanced)
% No target file or trace identifiers. First new request at row cut.
% Past rows are cut-history ... cut-1. Targets begin at cut+1.
arguments
    signals (:,:,:) single
    cut (1,1) double {mustBeInteger,mustBePositive}
    history (1,1) double {mustBeInteger,mustBePositive}
    horizon (1,1) double {mustBeInteger,mustBePositive}
    enhanced (1,1) logical = false
end
assert(size(signals,2)==8 && cut>history && cut+horizon<=size(signals,1));
% First five: sent reference, received angle, derived speed, age, repeat.
% Absolute source clock stays out of features to avoid event shortcuts.
past=signals(cut-history:cut-1,1:5+2*enhanced,:);
planned=signals(cut:cut+horizon-1,1,:);
end
