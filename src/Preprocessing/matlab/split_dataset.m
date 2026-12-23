function meta = split_dataset(varargin)
% SPLIT_DATASET Create leakage-safe splits in Dataset/Splits/<Variant>/ (MATLAB backend).
% Groups both exact byte-identical (SHA-256) and near-duplicate (64-bit dHash + 16x16 L1) covers.
% Modes:
%   'holdout'     -> split-<Seed>-matlab.csv (default ratios [6 1 3])
%   'cv_no_val'   -> split-<Seed>-cv<Folds>-noval-matlab.csv
%   'cv_with_val' -> split-<Seed>-cv<Folds>-val-matlab.csv

thisDir = fileparts(mfilename('fullpath'));
repoRoot = fileparts(fileparts(fileparts(thisDir)));

p = inputParser;
addParameter(p, 'DatasetRoot', fullfile(repoRoot, 'Dataset'));
addParameter(p, 'Variant', '256x256');
addParameter(p, 'Mode', 'holdout');
addParameter(p, 'Seed', 2026);
addParameter(p, 'Ratios', [6 1 3]);
addParameter(p, 'Folds', 5);
addParameter(p, 'InnerRatios', [7 1]);
addParameter(p, 'NearDupHamming', 4);
addParameter(p, 'NearDupL1', 2.0);
addParameter(p, 'Overwrite', false, @(x) islogical(x) && isscalar(x));
parse(p, varargin{:});
cfg = p.Results;

datasetRoot = char(cfg.DatasetRoot);
variant = char(cfg.Variant);
coverDir = fullfile(datasetRoot, 'Cover', variant);
coverMetaFile = fullfile(coverDir, 'preprocessing_metadata.json');
assert(isfile(coverMetaFile), 'Missing %s', coverMetaFile);
coverMeta = jsondecode(fileread(coverMetaFile));
assert(strcmp(coverMeta.backend, 'matlab'), ...
    'Backend conflict: cover variant "%s" uses backend "%s".', variant, coverMeta.backend);

splitDir = fullfile(datasetRoot, 'Splits', variant);
if ~isfolder(splitDir), mkdir(splitDir); end

switch cfg.Mode
    case 'holdout'
        csvName = sprintf('split-%d-matlab.csv', cfg.Seed);
    case 'cv_no_val'
        csvName = sprintf('split-%d-cv%d-noval-matlab.csv', cfg.Seed, cfg.Folds);
    case 'cv_with_val'
        csvName = sprintf('split-%d-cv%d-val-matlab.csv', cfg.Seed, cfg.Folds);
    otherwise
        error('Unsupported Mode: %s', cfg.Mode);
end
outCsv = fullfile(splitDir, csvName);
assert(~isfile(outCsv) || cfg.Overwrite, 'Split file exists: %s. Set Overwrite=true.', outCsv);

files = dir(fullfile(coverDir, '*.pgm'));
n = numel(files);
assert(n > 0, 'No cover PGMs found in %s', coverDir);

% Optional cover_index.csv lookup
sourceNames = repmat("BOSSBase", n, 1);
imageIds = (1:n)';
filenames = strings(n, 1);
for i = 1:n
    filenames(i) = string(files(i).name);
    [~, stem, ~] = fileparts(files(i).name);
    val = str2double(stem);
    if ~isnan(val), imageIds(i) = val; end
end
[imageIds, sortOrd] = sort(imageIds);
filenames = filenames(sortOrd);

% Compute SHA-256, 64-bit dHash, and 16x16 thumbnails
shas = strings(n, 1);
dhashes = zeros(n, 1, 'uint64');
thumbs = zeros(256, n, 'single');
for i = 1:n
    img = imread(fullfile(coverDir, char(filenames(i))));
    shas(i) = string(hashBytes(img(:)));
    small9x8 = single(imresize(img, [8 9], 'bilinear'));
    bits = small9x8(:, 2:9) > small9x8(:, 1:8);
    h = uint64(0);
    vec = bits(:);
    for b = 1:64
        if vec(b), h = bitset(h, b); end
    end
    dhashes(i) = h;
    t16 = single(imresize(img, [16 16], 'bilinear'));
    thumbs(:, i) = t16(:);
end

% Union-Find grouping: exact SHA matches + dHash<=NearDupHamming & L1<=NearDupL1
parent = 1:n;
[~, ~, shaGrp] = unique(shas);
for g = 1:max(shaGrp)
    idx = find(shaGrp == g);
    if numel(idx) > 1
        for k = 2:numel(idx)
            parent = unionNodes(parent, idx(1), idx(k));
        end
    end
end

if cfg.NearDupHamming >= 0
    % Check all pairs matching at least one 13-bit band of the 64-bit dHash
    starts = [1 14 27 40 53];
    widths = [13 13 13 13 12];
    for b = 1:5
        bandMask = bitshift(uint64(1), widths(b)) - 1;
        keys = bitand(bitshift(dhashes, -(starts(b)-1)), bandMask);
        [uKeys, ~, binIdx] = unique(keys);
        for k = 1:numel(uKeys)
            members = find(binIdx == k);
            if numel(members) > 1 && numel(members) <= 256
                for ii = 1:numel(members)-1
                    aIdx = members(ii);
                    for jj = ii+1:numel(members)
                        bIdx = members(jj);
                        x = bitxor(dhashes(aIdx), dhashes(bIdx));
                        if popcount64(x) <= cfg.NearDupHamming
                            if mean(abs(thumbs(:, aIdx) - thumbs(:, bIdx))) <= cfg.NearDupL1
                                parent = unionNodes(parent, aIdx, bIdx);
                            end
                        end
                    end
                end
            end
        end
    end
end

roots = zeros(n, 1);
for i = 1:n
    [roots(i), parent] = findRoot(parent, i);
end
[uRoots, ~, grpIdx] = unique(roots);
groupSizes = accumarray(grpIdx, 1);
groupIds = strings(n, 1);
dupCount = 0;
groupsCell = cell(numel(uRoots), 1);
for g = 1:numel(uRoots)
    members = find(grpIdx == g);
    groupsCell{g} = members;
    if numel(members) > 1
        dupCount = dupCount + 1;
        gid = sprintf('dup_%d', dupCount);
    else
        gid = sprintf('uniq_%d', imageIds(members(1)));
    end
    groupIds(members) = string(gid);
end

% Allocate groups into splits
oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
rng(cfg.Seed, 'twister');

tbl = table(imageIds, filenames, sourceNames, groupIds, ...
    'VariableNames', {'image_id', 'filename', 'source_dataset', 'group_id'});

switch cfg.Mode
    case 'holdout'
        caps = targetCounts(n, cfg.Ratios);
        bins = allocateGroups(groupsCell, caps, cfg.Seed);
        namesMap = ["train", "val", "test"];
        tbl.split = namesMap(bins)';
    case 'cv_no_val'
        caps = targetCounts(n, ones(1, cfg.Folds));
        bins = allocateGroups(groupsCell, caps, cfg.Seed);
        tbl.fold = bins' - 1;
    case 'cv_with_val'
        caps = targetCounts(n, ones(1, cfg.Folds));
        outer = allocateGroups(groupsCell, caps, cfg.Seed);
        tbl.outer_fold = outer' - 1;
        for f = 1:cfg.Folds
            col = strings(n, 1);
            col(outer == f) = "test";
            nonTestGroups = groupsCell(cellfun(@(g) outer(g(1)) ~= f, groupsCell));
            innerTotal = sum(cellfun(@numel, nonTestGroups));
            innerCaps = targetCounts(innerTotal, cfg.InnerRatios);
            flat = vertcat(nonTestGroups{:});
            localGroups = cell(numel(nonTestGroups), 1);
            pos = 0;
            for g = 1:numel(nonTestGroups)
                sz = numel(nonTestGroups{g});
                localGroups{g} = (pos+1:pos+sz)';
                pos = pos + sz;
            end
            rng(cfg.Seed + 1009 * f, 'twister');
            innerBins = allocateGroups(localGroups, innerCaps, cfg.Seed + 1009 * f);
            for k = 1:numel(flat)
                if innerBins(k) == 1
                    col(flat(k)) = "train";
                else
                    col(flat(k)) = "val";
                end
            end
            tbl.(sprintf('fold_%d', f-1)) = col;
        end
end

writetable(tbl, outCsv);

stegoVariantRoot = fullfile(datasetRoot, 'Stego', variant);
if isfolder(stegoVariantRoot)
    stegoDirs = dir(stegoVariantRoot);
    for s = 1:numel(stegoDirs)
        if ~stegoDirs(s).isdir || startsWith(stegoDirs(s).name, '.')
            continue;
        end
        subDir = fullfile(stegoVariantRoot, stegoDirs(s).name);
        genMetaFile = fullfile(subDir, 'generation.json');
        if isfile(genMetaFile)
            genMeta = jsondecode(fileread(genMetaFile));
            if isfield(genMeta, 'backend') && ~strcmp(genMeta.backend, 'matlab')
                continue;
            end
        end
        writetable(tbl, fullfile(subDir, csvName));
    end
end

fpTbl = table(filenames, shas, arrayfun(@(x) string(dec2hex(x, 16)), dhashes), groupIds, ...
    'VariableNames', {'filename', 'pixel_sha256_column_major', 'dhash64_hex', 'group_id'});
writetable(fpTbl, fullfile(splitDir, 'cover_fingerprints.csv'));

meta = struct('backend', 'matlab', 'variant', variant, 'mode', cfg.Mode, ...
    'seed', cfg.Seed, 'total_images', n, 'duplicate_groups_count', dupCount, ...
    'split_csv', csvName, 'matlab_version', version);
fid = fopen(strrep(outCsv, '.csv', '.json'), 'w');
assert(fid ~= -1);
c = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(meta));
fprintf('[matlab split] DONE: %s (%d images, %d dup groups)\n', outCsv, n, dupCount);
end

function parent = unionNodes(parent, a, b)
[ra, parent] = findRoot(parent, a);
[rb, parent] = findRoot(parent, b);
if ra ~= rb, parent(rb) = ra; end
end

function [r, parent] = findRoot(parent, x)
r = x;
while parent(r) ~= r, r = parent(r); end
while parent(x) ~= r
    nxt = parent(x);
    parent(x) = r;
    x = nxt;
end
end

function c = popcount64(x)
c = 0;
for b = 1:64
    if bitget(x, b), c = c + 1; end
end
end

function counts = targetCounts(total, ratios)
raw = total * double(ratios) / sum(double(ratios));
counts = round(raw);
counts(end) = counts(end) + (total - sum(counts));
end

function assignment = allocateGroups(groups, capacities, seed)
rng(seed, 'twister');
isMulti = cellfun(@(g) numel(g) > 1, groups);
multi = groups(isMulti);
singles = groups(~isMulti);
if ~isempty(multi), multi = multi(randperm(numel(multi))); end
if ~isempty(singles), singles = singles(randperm(numel(singles))); end
rem = capacities;
assignment = zeros(sum(cellfun(@numel, groups)), 1);
for i = 1:numel(multi)
    g = multi{i};
    eligible = find(rem >= numel(g));
    assert(~isempty(eligible), 'Duplicate group exceeds bin capacities.');
    [~, bestIdx] = max(rem(eligible) ./ capacities(eligible));
    b = eligible(bestIdx);
    assignment(g) = b;
    rem(b) = rem(b) - numel(g);
end
pos = 1;
for b = 1:numel(capacities)
    for k = 1:rem(b)
        assignment(singles{pos}) = b;
        pos = pos + 1;
    end
end
end

function value = hashBytes(bytes)
digest = java.security.MessageDigest.getInstance('SHA-256');
digest.update(typecast(uint8(bytes(:)), 'int8'));
out = typecast(digest.digest(), 'uint8');
value = lower(reshape(dec2hex(out, 2)', 1, []));
end
