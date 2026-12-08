function probe_sum_trees(outpath, set)
% Addition trees of MATLAB's sum for the vector lengths and array shapes the
% CMR pipeline uses (fprev_tree.m). Run once with -singleCompThread and once
% without, to see whether the multithreaded session adds in another order.
%   outpath - .mat file (-v7) to write
%   set     - 'vec' (vectors of many lengths), 'shapes' (the pipeline's
%             matrix and N-d reductions) or 'big' (lengths 20001 etc.)
R = struct();
R.nthreads = maxNumCompThreads;
R.version = version;
t0 = tic;
switch set
    case 'vec'
        lens = [2:140, 150, 160, 180, 199, 200, 201, 255, 256, 257, 300, 499, 500, 501, ...
            511, 512, 513, 999, 1000, 1023, 1024, 1025, 1498];
        R.lens = lens;
        forms = {'row', 'col', 'row2', 'rowomit', 'colomit'};
        for fi = 1:numel(forms)
            for n = lens
                R.(sprintf('%s_%d', forms{fi}, n)) = fprev_tree(vecform(forms{fi}), n);
            end
            fprintf('%s done (%.1f s)\n', forms{fi}, toc(t0));
        end
    case 'shapes'
        % sum(PSTHinhib,1): 18 x 500, every column alike? (columns 1, 2, 250, 500)
        for c = [1 2 250 500]
            R.(sprintf('d1_18x500_c%d', c)) = fprev_tree(@(v) pick(sum(put_col(18, 500, c, v), 1), c), 18);
        end
        % column sums of R x 500 for a general rule
        for r = 2:40
            R.(sprintf('d1_%dx500_c1', r)) = fprev_tree(@(v) pick(sum(put_col(r, 500, 1, v), 1), 1), r);
        end
        % mean(temp0,2), temp0 7 x 500 (rows 1, 2, 7)
        for r = [1 2 7]
            R.(sprintf('d2_7x500_r%d', r)) = fprev_tree(@(v) pick(sum(put_row(7, 500, r, v), 2), r), 500);
        end
        R.d2_1x500 = fprev_tree(@(v) sum(v, 2), 500);
        % CMR (5 x nCond x 5) mean over dim 1, dprime (nCond x 5 x 2 x 7) over dim 2,
        % CMR_avethresh (nCond x 5) over dim 2, for nCond = 3 (Fig. 4) and 5 (Figs. 6/7)
        for nc = [3 5]
            R.(sprintf('d1_5x%dx5', nc)) = fprev_tree(@(v) pick(sum(put_nd([5 nc 5], {':', 2, 3}, v), 1), [1 2 3]), 5);
            R.(sprintf('d2_%dx5x2x7', nc)) = fprev_tree(@(v) pick(sum(put_nd([nc 5 2 7], {2, ':', 2, 6}, v), 2), [2 1 2 6]), 5);
            R.(sprintf('d2_%dx5', nc)) = fprev_tree(@(v) pick(sum(put_nd([nc 5], {2, ':'}, v), 2), [2 1]), 5);
        end
        % nansum of the 6-element column in growthfit
        R.colomit_6 = fprev_tree(@(v) sum(v(:), 'omitnan'), 6);
    case 'big'
        for n = [2047 2048 2049 4096 8192 16384 20001]
            R.(sprintf('row_%d', n)) = fprev_tree(@(v) sum(v), n);
            R.(sprintf('col_%d', n)) = fprev_tree(@(v) sum(v(:)), n);
            fprintf('n = %d done (%.1f s)\n', n, toc(t0));
        end
end
R.elapsed = toc(t0);
save(outpath, '-struct', 'R', '-v7');
fprintf('probe_sum_trees(%s): %d threads, %.1f s, wrote %s\n', set, R.nthreads, R.elapsed, outpath);
end

function f = vecform(name)
switch name
    case 'row',     f = @(v) sum(v);
    case 'col',     f = @(v) sum(v(:));
    case 'row2',    f = @(v) sum(v, 2);
    case 'rowomit', f = @(v) sum(v, 'omitnan');
    case 'colomit', f = @(v) sum(v(:), 'omitnan');
end
end

function y = pick(s, idx)
if isscalar(idx)
    y = s(idx);
else
    c = num2cell(idx);
    y = s(c{:});
end
end

function M = put_col(r, c, k, v)
M = zeros(r, c);
M(:, k) = v(:);
end

function M = put_row(r, c, k, v)
M = zeros(r, c);
M(k, :) = v;
end

function A = put_nd(sz, sub, v)
A = zeros(sz);
A(sub{:}) = v;
end
