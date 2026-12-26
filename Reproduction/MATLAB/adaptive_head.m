function o = adaptive_head(F, W, gate, wantCam)
%ADAPTIVE_HEAD  Adaptive Attention module and classifier, applied to stored backbone features.
%   F        7 x 7 x 1280 x N features of the layer 'efficientnet-b0|model|head|MulLayer'
%   W        weights, a structure made by recompute_from_model.m
%   gate     [] for the learned gate, or fixed weights [identity channel spatial]
%   wantCam  true to compute the Grad-CAM maps of the predicted class
%   o.p      class probabilities (4 x N);  o.g gate weights (3 x N);  o.cam maps (7 x 7 x N)
if nargin < 3, gate = []; end
if nargin < 4, wantCam = false; end
F = double(F); [h, w, C, N] = size(F);
relu = @(x) max(x, 0); sigm = @(x) 1 ./ (1 + exp(-x));
avg = reshape(mean(mean(F, 1), 2), C, N); mx = reshape(max(max(F, [], 1), [], 2), C, N);
mlp = @(d) W.Wc2 * relu(W.Wc1 * d + W.bc1) + W.bc2;
cw = sigm(mlp(avg) + mlp(mx));                                   % channel weights
sw = zeros(h, w, N);                                             % spatial weights
for n = 1:N
    q = zeros(h, w); Q = cat(3, mean(F(:,:,:,n), 3), max(F(:,:,:,n), [], 3));
    for k = 1:2, q = q + conv2(Q(:,:,k), rot90(W.Ws(:,:,k), 2), 'same'); end
    sw(:,:,n) = sigm(q + W.bs);
end
if isempty(gate), g = softmax1(W.Wg2 * relu(W.Wg1 * avg + W.bg1) + W.bg2); else, g = repmat(gate(:), 1, N); end
pooled = zeros(C, N); Z = cell(1, N);
for n = 1:N
    f = reshape(F(:,:,:,n), h * w, C);
    z = g(1,n) * f + g(2,n) * f .* cw(:,n).' + g(3,n) * f .* reshape(sw(:,:,n), h * w, 1);
    pooled(:,n) = mean(z, 1).';
    if wantCam, Z{n} = z; end
end
s = W.scale ./ sqrt(W.var + W.eps);
a = (W.F1 * pooled + W.f1 - W.mean) .* s + W.offset;             % fully connected layer, batch normalisation
o.p = softmax1(W.F2 * relu(a) + W.f2); o.g = g; o.cam = [];
if wantCam
    [~, k] = max(o.p, [], 1); o.cam = zeros(h, w, N);
    for n = 1:N                                                  % the gradient is constant over space, so this Grad-CAM is exact
        c = W.F1.' * ((a(:,n) > 0) .* s .* W.F2(k(n),:).') / (h * w);
        o.cam(:,:,n) = reshape(relu(Z{n} * c), h, w);
    end
end
end

function p = softmax1(x)
x = exp(x - max(x, [], 1)); p = x ./ sum(x, 1);
end
