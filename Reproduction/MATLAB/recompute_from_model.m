function recompute_from_model(imageRoot, modelFile, manifestFile, dataFile, outFile, reader)
%RECOMPUTE_FROM_MODEL  Repeats the tests of the trained Adaptive Attention model in MATLAB.
%   recompute_from_model('BrainTumorDataset', 'TrainedModels/efficientnet_adaptive_attention_softmax.mat', ...
%                        'split_manifest.csv', 'figure_data.mat', 'figure_data_matlab.mat')
%   Computes predictions, gate weights, the gate and resizing tests, Grad-CAM and the occlusion test for the
%   979 held-out images, compares them with the stored values and saves them in outFile. Then draw the figures
%   from your own numbers:   make_all_figures('figure_data_matlab.mat', 'figures_from_my_model')
%
%   Needs Deep Learning Toolbox and, on the path, AdaptiveAttentionLayer.m and adaptive_head.m.
%   A GPU is used if there is one; without it, allow about an hour.
if nargin < 5, outFile = 'figure_data_matlab.mat'; end
if nargin < 6, reader = @read_network; end
D = load(dataFile); [features, W] = reader(modelFile);
L = regexp(fileread(manifestFile), '\r?\n', 'split'); n = numel(D.manifestRow); path = cell(n, 1);
for i = 1:n, c = regexp(L{D.manifestRow(i) + 1}, ',', 'split'); path{i} = fullfile(imageRoot, c{1}, c{2}, c{3}); end
y = D.trueClass(:); clean = D.stratum(:) == 3; test = find(D.isTest(:) == 1);

fprintf('Images and predictions ...\n');
X = read_images(path, 'bilinear', true); F = features(X); O = run(F, W, []); p = O.pred;
fprintf('  correct test images          %d of 489 (paper: 475)\n', sum(p(test) == y(test)));
fprintf('  correct held-out images      %d of 979 (paper: 929)\n', sum(p == y));
fprintf('  predictions that differ      %d\n', sum(p ~= D.predicted(:)));
fprintf('  largest gate difference      %.2g\n', max(max(abs(O.g - D.gate))));
N = D; N.predicted = p; N.gate = O.g;

fprintf('Gate test ...\n'); G = {[], [1 0 0], [0 1 0], [0 0 1], [1 1 1] / 3};
for k = 1:5, Q = run(F, W, G{k}); N.gateClean(k,:) = [sum(Q.pred(clean) == y(clean)), sum(clean)]; end
show(D.gateNames, N.gateClean, D.gateClean);

fprintf('Resizing test ...\n'); R = {'bilinear', true; 'bicubic', true; 'bilinear', false; 'nearest', false};
for k = 1:4
    if k == 1, q = p; else, Q = run(features(read_images(path, R{k,1}, R{k,2})), W, []); q = Q.pred; end
    N.resizeClean(k,:) = [sum(q(clean) == y(clean)), sum(clean)];
end
show(D.resizeNames, N.resizeClean, D.resizeClean);

fprintf('Grad-CAM and occlusion ...\n');
XT = X(:,:,:,test); C = run(F(:,:,:,test), W, [], true); m = numel(test); base = C.P(sub2ind([4 m], C.pred.', 1:m)).';
N.images9 = squeeze(XT(:,:,1,D.testIndex9)); N.cam9 = C.cam(:,:,D.testIndex9); N.imagesS3 = squeeze(XT(:,:,1,D.testIndexS3)); N.camS3 = C.cam(:,:,D.testIndexS3);
top = zeros(10, m); low = top; head = cell(1, m);
for i = 1:m
    [~, o] = sort(reshape(C.cam(:,:,i), 49, 1), 'descend'); top(:,i) = o(1:10); low(:,i) = o(end-9:end);
    g = mean(double(XT(:,:,:,i)), 3); b = squeeze(mean(mean(reshape(g, 32, 7, 32, 7), 1), 3)); head{i} = find(b(:) > 10); if numel(head{i}) < 10, head{i} = (1:49).'; end
end
fall = @(cells) drop(features(cover(XT, cells)), W, C.pred, base);
r = zeros(m, 1); set_seed(42); for t = 1:5, s = zeros(10, m); for i = 1:m, h = head{i}(randperm(numel(head{i}))); s(:,i) = h(1:10); end, r = r + fall(s) / 5; end
N.occlusion = [fall(top), r, fall(low)];
fprintf('  fall in class probability    highest %.3f, random %.3f, lowest %.3f\n', mean(N.occlusion)); fprintf('  paper                        highest %.3f, random %.3f, lowest %.3f\n', mean(D.occlusion));
fprintf('  (the random cells are drawn anew, so the second value differs slightly)\n');
save(outFile, '-struct', 'N', '-v7'); fprintf('Saved %s\n', outFile);
end

% ----------------------------------------------------------------------- network
function [features, W] = read_network(modelFile)
S = load(modelFile); net = S.netAdaptiveTrained; L = net.Layers; pick = @(n) L(strcmp({L.Name}, n));
a = pick('adaptive_attention'); for n = {'Wc1','bc1','Wc2','bc2','Ws','bs','Wg1','bg1','Wg2','bg2'}, W.(n{1}) = num(a.(n{1})); end
W.Ws = reshape(W.Ws, 7, 7, 2); W.bs = W.bs(1); for n = {'bc1','bc2','bg1','bg2'}, W.(n{1}) = W.(n{1})(:); end
c = pick('fc_adaptive'); W.F1 = num(c.Weights); W.f1 = num(c.Bias); W.f1 = W.f1(:); c = pick('fc_adaptive_out'); W.F2 = num(c.Weights); W.f2 = num(c.Bias); W.f2 = W.f2(:);
b = pick('bn_adaptive'); W.mean = num(b.TrainedMean); W.var = num(b.TrainedVariance); W.scale = num(b.Scale); W.offset = num(b.Offset); W.eps = double(b.Epsilon);
for n = {'mean','var','scale','offset'}, W.(n{1}) = W.(n{1})(:); end
features = @(X) backbone(net, X);
end

function v = num(v), if isa(v, 'dlarray'), v = extractdata(v); end, v = double(gather(v)); end

function F = backbone(net, X)
N = size(X, 4); F = zeros(7, 7, 1280, N, 'single');
for i = 1:32:N
    j = min(i + 31, N); x = dlarray(single(X(:,:,:,i:j)), 'SSCB'); if canUseGPU, x = gpuArray(x); end
    F(:,:,:,i:j) = gather(extractdata(predict(net, x, 'Outputs', 'efficientnet-b0|model|head|MulLayer')));
end
end

% ----------------------------------------------------------------------- helpers
function O = run(F, W, gate, cam)
if nargin < 4, cam = false; end
N = size(F, 4); O.P = zeros(4, N); O.g = zeros(N, 3); O.cam = zeros(7, 7, N);
for i = 1:32:N
    j = min(i + 31, N); o = adaptive_head(F(:,:,:,i:j), W, gate, cam); O.P(:,i:j) = o.p; O.g(i:j,:) = o.g.'; if cam, O.cam(:,:,i:j) = o.cam; end
end
[~, k] = max(O.P, [], 1); O.pred = k(:);
end

function X = read_images(path, method, antialias)
X = zeros(224, 224, 3, numel(path), 'uint8');
for i = 1:numel(path)
    I = imread(path{i}); if size(I, 3) == 1, I = cat(3, I, I, I); end
    if strcmp(method, 'nearest'), X(:,:,:,i) = imresize(I, [224 224], 'nearest'); else, X(:,:,:,i) = imresize(I, [224 224], method, 'Antialiasing', antialias); end
end
end

function X = cover(X, cells)
% replaces cells of the 7 x 7 map (32 x 32 pixels each) by the mean of the image
for i = 1:size(X, 4)
    v = uint8(floor(mean(reshape(double(X(:,:,:,i)), [], 1)))); [r, c] = ind2sub([7 7], cells(:,i));
    for k = 1:numel(r), X((r(k)-1)*32 + (1:32), (c(k)-1)*32 + (1:32), :, i) = v; end
end
end

function d = drop(F, W, k, base), Q = run(F, W, []); d = base - Q.P(sub2ind(size(Q.P), k.', 1:numel(k))).'; end

function show(names, a, b)
for i = 1:size(a, 1), fprintf('  %-22s %d of %d clean images (paper: %d)\n', strtrim(char(names{i})), a(i,1), a(i,2), b(i,1)); end
end

function set_seed(s), if exist('OCTAVE_VERSION', 'builtin'), rand('twister', s); randperm(1); else, rng(s, 'twister'); end, end
