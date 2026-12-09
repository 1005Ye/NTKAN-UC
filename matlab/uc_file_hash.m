function hex = uc_file_hash(path)
% Streaming SHA-256 for dataset/version matching; no files are changed.
f=fopen(path,'rb'); assert(f>=0,'Cannot read %s',path);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
md=java.security.MessageDigest.getInstance('SHA-256');
while true
    bytes=fread(f,1048576,'*uint8');
    if isempty(bytes), break; end
    md.update(typecast(bytes,'int8'));
end
value=typecast(md.digest(),'uint8');
hex=lower(reshape(dec2hex(value,2)',1,[]));
end
