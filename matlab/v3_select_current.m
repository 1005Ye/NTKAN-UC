function selected = v3_select_current(lib,U)
selected=zeros(size(U,1),1);
for g=1:size(U,1)
    rows=lib.Rows{g};found=rows(all(lib.U(rows,:)==U(g,:),2));
    assert(numel(found)==1,'Current U is not a unique legal reachable trajectory');selected(g)=found;
end
end
