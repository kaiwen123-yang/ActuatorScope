function y=predict_small(model,kind,x)
if kind=="MLP"
    z=dlarray(reshape(x,500,[]),"CB");
else
    z=dlarray(permute(x,[2 1 3]),"CTB");
end
y=double(extractdata(predict(model,z)));
assert(isequal(size(y),[200 size(x,3)]) && all(isfinite(y),'all'));
end
