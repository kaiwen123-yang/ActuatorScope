function hashes=wavehash(x)
% One SHA-256 per trace, channels concatenated, little-endian single.
assert(isa(x,'single') && all(isfinite(x),'all'));
[~,~,endian]=computer;
hashes=strings(size(x,3),1);
digest=java.security.MessageDigest.getInstance('SHA-256');
for j=1:numel(hashes)
    one=x(:,:,j);
    if endian=='B'
        one=swapbytes(one);
    end
    digest.update(typecast(one(:),'int8'));
    hashes(j)=lower(string(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[])));
end
end
