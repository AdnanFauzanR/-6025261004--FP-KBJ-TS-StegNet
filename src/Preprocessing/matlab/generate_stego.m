function report = generate_stego(varargin)
% GENERATE_STEGO Generate stego PGMs from MATLAB-preprocessed Dataset/Cover/<Variant>/.
% Requires cover variant backend == 'matlab'.
%
% Example:
%   generate_stego('Variant', '256x256', 'Algorithms', {'S-UNIWARD','WOW','HILL'}, 'Payloads', [0.1 0.2 0.4]);

thisDir = fileparts(mfilename('fullpath'));
repoRoot = fileparts(fileparts(fileparts(thisDir)));

p = inputParser;
addParameter(p, 'DatasetRoot', fullfile(repoRoot, 'Dataset'));
addParameter(p, 'Variant', '256x256');
addParameter(p, 'Algorithms', {'S-UNIWARD', 'WOW', 'HILL'});
addParameter(p, 'Payloads', [0.1 0.2 0.3 0.4]);
addParameter(p, 'MaxImages', Inf);
addParameter(p, 'BaseSeed', 2026);
addParameter(p, 'Seed', []);
addParameter(p, 'Overwrite', false, @(x) islogical(x) && isscalar(x));
parse(p, varargin{:});
cfg = p.Results;
if ~isempty(cfg.Seed)
    cfg.BaseSeed = double(cfg.Seed);
end

datasetRoot = char(cfg.DatasetRoot);
variant = char(cfg.Variant);
coverDir = fullfile(datasetRoot, 'Cover', variant);
coverMetaFile = fullfile(coverDir, 'preprocessing_metadata.json');
assert(isfile(coverMetaFile), 'Missing %s. Run preprocess_resize.m first.', coverMetaFile);
coverMeta = jsondecode(fileread(coverMetaFile));
assert(strcmp(coverMeta.backend, 'matlab'), ...
    'Backend conflict: cover variant "%s" uses backend "%s".', variant, coverMeta.backend);

toolDir = fullfile(thisDir, 'stego_tools');
addpath(toolDir);
assert(exist('padarray', 'file') ~= 0 && exist('imfilter', 'file') ~= 0, ...
    'Image Processing Toolbox is required.');
sourceInfo = jsondecode(fileread(fullfile(toolDir, 'sources.json')));

% Map canonical user-friendly names to internal MATLAB *_seeded filenames.
rawAlgos = cellstr(string(cfg.Algorithms));
canonAlgos = cell(size(rawAlgos));
internalAlgos = cell(size(rawAlgos));
for a = 1:numel(rawAlgos)
    key = upper(strrep(strtrim(rawAlgos{a}), '_', '-'));
    switch key
        case {'S-UNIWARD', 'SUNIWARD'}
            canonAlgos{a} = 'S-UNIWARD';
            internalAlgos{a} = 'S_UNIWARD';
        case 'WOW'
            canonAlgos{a} = 'WOW';
            internalAlgos{a} = 'WOW';
        case 'HILL'
            canonAlgos{a} = 'HILL';
            internalAlgos{a} = 'HILL';
        otherwise
            error('Unsupported algorithm: %s. Expected S-UNIWARD, WOW, or HILL.', rawAlgos{a});
    end
end
knownOrder = {'WOW', 'S_UNIWARD', 'HILL'};

files = dir(fullfile(coverDir, '*.pgm'));
assert(~isempty(files), 'No cover PGM files found in %s', coverDir);
n = min(numel(files), cfg.MaxImages);
files = files(1:n);

% Preflight every output directory.
for a = 1:numel(canonAlgos)
    for payload = cfg.Payloads(:)'
        outDir = fullfile(datasetRoot, 'Stego', variant, sprintf('%s-%g bpp', canonAlgos{a}, payload));
        genFile = fullfile(outDir, 'generation.json');
        if isfile(genFile)
            oldGen = jsondecode(fileread(genFile));
            assert(strcmp(oldGen.backend, 'matlab'), 'Backend conflict on %s', outDir);
        end
        existing = dir(fullfile(outDir, '*.pgm'));
        assert(isempty(existing) || cfg.Overwrite, ...
            'Output folder already contains PGMs: %s. Use Overwrite=true.', outDir);
    end
end

oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
rows = cell(0, 5);

for a = 1:numel(canonAlgos)
    canon = canonAlgos{a};
    internal = internalAlgos{a};
    algoIdx = find(strcmp(knownOrder, internal));
    for payload = cfg.Payloads(:)'
        outDir = fullfile(datasetRoot, 'Stego', variant, sprintf('%s-%g bpp', canon, payload));
        if ~isfolder(outDir), mkdir(outDir); end

        seeds = zeros(n, 1);
        changed = zeros(n, 1);
        fractions = zeros(n, 1);
        timer = tic;
        for i = 1:n
            coverFile = fullfile(coverDir, files(i).name);
            cover = imread(coverFile);
            [~, stem, ~] = fileparts(files(i).name);
            imgId = str2double(stem);
            if isnan(imgId), imgId = i; end

            seeds(i) = cfg.BaseSeed + algoIdx * 10000000 + round(payload * 1000) * 10001 + imgId;
            rng(seeds(i), 'twister');
            switch internal
                case 'WOW'
                    raw = WOW_seeded(cover, payload, struct('p', -1));
                case 'S_UNIWARD'
                    raw = S_UNIWARD_seeded(coverFile, payload);
                case 'HILL'
                    raw = HILL_seeded(coverFile, payload);
            end
            delta = double(raw) - double(cover);
            assert(isequal(size(raw), size(cover)) && all(isfinite(raw(:))) && ...
                all(raw(:) >= 0 & raw(:) <= 255) && all(ismember(delta(:), [-1 0 1])), ...
                'Invalid simulator pixel output: %s (%s)', canon, files(i).name);
            stego = uint8(raw);
            outFile = fullfile(outDir, files(i).name);
            imwrite(stego, outFile, 'pgm');
            assert(isequal(imread(outFile), stego), 'Lossless PGM verification failed: %s', outFile);

            changed(i) = nnz(delta);
            fractions(i) = changed(i) / numel(cover);
            if i == 1 || mod(i, 500) == 0 || i == n
                fprintf('[matlab stego] %s | %g bpp | %d/%d | %.1fs\n', canon, payload, i, n, toc(timer));
            end
        end

        manifest = table(string({files.name})', seeds, changed, fractions, ...
            'VariableNames', {'filename', 'seed', 'changed_pixels', 'change_fraction'});
        writetable(manifest, fullfile(outDir, 'manifest.csv'));

        meta = struct('status', 'complete', 'backend', 'matlab', ...
            'algorithm', internal, 'algorithm_canonical', canon, ...
            'payload_bpp', payload, 'cover_variant', variant, ...
            'cover_dir', ['Dataset/Cover/' variant], 'image_count', n, ...
            'base_seed', cfg.BaseSeed, ...
            'seed_formula', 'base_seed + algorithm_index*10000000 + round(payload_bpp*1000)*10001 + image_id', ...
            'matlab_version', version, 'embedding', 'entropy-bound simulation, not STC message embedding', ...
            'elapsed_seconds', toc(timer), 'sources', sourceInfo);
        fid = fopen(fullfile(outDir, 'generation.json'), 'w');
        assert(fid ~= -1, 'Cannot write generation.json');
        c = onCleanup(@() fclose(fid)); %#ok<NASGU>
        fprintf(fid, '%s\n', jsonencode(meta));
        rows(end+1, :) = {canon, payload, n, mean(fractions), meta.elapsed_seconds}; %#ok<AGROW>
    end
end

report = cell2table(rows, 'VariableNames', {'algorithm', 'payload_bpp', 'images', 'mean_change_fraction', 'seconds'});
disp(report);
end
