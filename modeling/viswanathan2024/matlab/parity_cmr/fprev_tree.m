function rows = fprev_tree(f, n)
% Reveal the addition tree a MATLAB reduction uses, after FPRev (Xie et al.,
% "Revealing floating-point accumulation orders in software/hardware
% implementations", 2024).
%   f    - function handle: f(v) returns the reduction of the 1 x n vector v
%   n    - number of terms
%   rows - [i j L] (1-based): with v(i) = 2^70, v(j) = -2^70 and ones
%          elsewhere, f(v) = n - L, where L is the number of terms below
%          the lowest common ancestor of terms i and j in the addition
%          tree. Every 1 added to a partial sum holding +-2^70 is absorbed;
%          after +2^70 and -2^70 cancel, the remaining ones add exactly.
% The search is recursive: for a subtree with leaf set G, probe its first
% leaf against all others; leaves with the same L form one complete sibling
% subtree, which is then searched the same way. python/vtc/mlreduce.py
% rebuilds the tree from rows.
M = 2^70;
v = ones(1, n);
stack = {1:n};
rows = zeros(0, 3);
while ~isempty(stack)
    G = stack{end};
    stack(end) = [];
    if numel(G) < 2
        continue
    end
    i = G(1);
    J = G(2:end);
    L = zeros(size(J));
    v(i) = M;
    for t = 1:numel(J)
        v(J(t)) = -M;
        L(t) = n - f(v);
        v(J(t)) = 1;
    end
    v(i) = 1;
    rows = [rows; repmat(i, numel(J), 1), J(:), L(:)]; %#ok<AGROW>
    u = unique(L);
    for s = u(:)'
        stack{end+1} = J(L == s); %#ok<AGROW>
    end
end
end
