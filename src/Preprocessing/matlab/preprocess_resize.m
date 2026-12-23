function meta = preprocess_resize(varargin)
% PREPROCESS_RESIZE Resize raw cover datasets into Dataset/Cover/<Variant>/ (MATLAB backend).
%
% Example:
%   preprocess_resize('Sources', {'BOSSBase'}, 'ImageSize', [256 256], 'Variant', '256x256');
%   preprocess_resize('Sources', {'BOSSBase','BOWS2'}, 'ImageSize', [256 256], 'Variant', '256x256_merged');

thisDir = fileparts(mfilename('fullpath'));
repoRoot = fileparts(fileparts(fileparts(thisDir)));

p = inputParser;
addParameter(p, 'DatasetRoot', fullfile(repoRoot, 'Dataset'));
addParameter(p, 'Sources', {'BOSSBase'});
addParameter(p, 'ImageSize', [256 256]);
addParameter(p, 'Variant', '');
addParameter(p, 'MaxImagesPerSource', Inf);
addParameter(p, 'Overwrite', false, @(x) islogical(x) && isscalar(x));
parse(p, varargin{:});
cfg = p.Results;

sources = cellstr(string(cfg.Sources));
targetSize = double(cfg.ImageSize);
assert(numel(targetSize) == 2 && all(targetSize > 0), 'ImageSize must be [H W].');

variantName = char(cfg.Variant);
if isempty(variantName)
    variantName = sprintf('%dx%d', targetSize(1), targetSize(2));
end

coverDir = fullfile(char(cfg.DatasetRoot), 'Cover', variantName);
metaFile = fullfile(coverDir, 'preprocessing_metadata.json');
if isfile(metaFile)
    existing = jsondecode(fileread(metaFile));
    assert(strcmp(existing.backend, 'matlab'), ...
        'Backend conflict: %s belongs to backend "%s". Never mix MATLAB and Python.', ...
        coverDir, existing.backend);
    assert(cfg.Overwrite, 'Cover variant already exists: %s. Pass Overwrite=true.', coverDir);
end

if ~isfolder(coverDir)
    mkdir(coverDir);
end

singleBoss = (numel(sources) == 1) && strcmp(sources{1}, 'BOSSBase');
exts = {'.pgm', '.png', '.bmp', '.tif', '.tiff'};

rows = cell(0, 6);
runningId = 0;
timer = tic;

for s = 1:numel(sources)
    srcName = sources{s};
    srcDir = fullfile(char(cfg.DatasetRoot), srcName);
    assert(isfolder(srcDir), 'Raw dataset folder not found: %s', srcDir);

    allEntries = dir(srcDir);
    allEntries = allEntries(~[allEntries.isdir]);
    keepMask = false(numel(allEntries), 1);
    for k = 1:numel(allEntries)
        [~, ~, ext] = fileparts(allEntries(k).name);
        keepMask(k) = any(strcmpi(ext, exts));
    end
    files = allEntries(keepMask);
    nTake = min(numel(files), cfg.MaxImagesPerSource);

    for k = 1:nTake
        runningId = runningId + 1;
        inName = files(k).name;
        [~, stem, ~] = fileparts(inName);
        if singleBoss && ~isnan(str2double(stem))
            imageId = str2double(stem);
            outName = sprintf('%d.pgm', imageId);
        else
            imageId = runningId;
            safeSrc = lower(strrep(srcName, ' ', '_'));
            outName = sprintf('%s_%s.pgm', safeSrc, stem);
        end

        rawImg = imread(fullfile(srcDir, inName));
        if ndims(rawImg) == 3
            rawImg = rgb2gray(rawImg);
        end
        rawImg = uint8(rawImg);
        if ~isequal(size(rawImg), targetSize)
            resized = imresize(rawImg, targetSize, 'bilinear', 'Antialiasing', true);
        else
            resized = rawImg;
        end
        outFile = fullfile(coverDir, outName);
        imwrite(resized, outFile, 'pgm');
        assert(isequal(imread(outFile), resized), 'Lossless PGM check failed: %s', outFile);

        rows(end+1, :) = {imageId, outName, srcName, inName, targetSize(2), targetSize(1)}; %#ok<AGROW>
        if mod(runningId, 1000) == 0
            fprintf('[matlab resize] %d images -> %s (%.1fs)\n', runningId, coverDir, toc(timer));
        end
    end
end

indexTable = cell2table(rows, 'VariableNames', ...
    {'image_id', 'filename', 'source_dataset', 'original_filename', 'width', 'height'});
writetable(indexTable, fullfile(coverDir, 'cover_index.csv'));

meta = struct('backend', 'matlab', 'variant', variantName, ...
    'image_size', targetSize, 'sources', {sources}, ...
    'image_count', runningId, 'resize_method', 'matlab_imresize_bilinear_antialiasing', ...
    'index_file', 'cover_index.csv', 'matlab_version', version);

fid = fopen(metaFile, 'w');
assert(fid ~= -1, 'Cannot write preprocessing_metadata.json');
c = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(meta));
fprintf('[matlab resize] DONE: %d images in %.1fs -> %s\n', runningId, toc(timer), coverDir);
end
