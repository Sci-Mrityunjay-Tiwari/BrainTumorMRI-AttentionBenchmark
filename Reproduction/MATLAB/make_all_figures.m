function make_all_figures(dataFile, outDir)
%MAKE_ALL_FIGURES  Draws every figure of the paper, the supplement and the graphical abstract.
%   make_all_figures                               reads figure_data.mat, writes to the folder figures_matlab
%   make_all_figures('my_data.mat','my_folder')    other input or output
%   Each figure is saved as PDF, SVG and PNG. Counts, intervals and matrices are computed here from the
%   predictions of the single images; figure_data.mat holds no finished numbers except Table 6.
%   Needs MATLAB only, no toolbox. Runs in GNU Octave as well (PNG and SVG only).
if nargin < 1, dataFile = 'figure_data.mat'; end
if nargin < 2, outDir = 'figures_matlab'; end
if ~exist(outDir, 'dir'), mkdir(outDir); end
D = load(dataFile);
save_fig(fig_design(),            outDir, 'Figure_1');
save_fig(fig_architecture(),      outDir, 'Figure_2');
save_fig(fig_strata(D),           outDir, 'Figure_3');
save_fig(fig_models(D),           outDir, 'Figure_4');
save_fig(fig_collections(D),      outDir, 'Figure_5');
save_fig(fig_confusion(D),        outDir, 'Figure_6');
save_fig(fig_gate(D),             outDir, 'Figure_7');
save_fig(fig_probes(D),           outDir, 'Figure_8');
save_fig(fig_gradcam(D),          outDir, 'Figure_9');
save_fig(fig_occlusion(D),        outDir, 'Figure_10');
save_fig(fig_benchmark(D),        outDir, 'Figure_S1');
save_fig(fig_confusion_others(D), outDir, 'Figure_S2');
save_fig(fig_gradcam_many(D),     outDir, 'Figure_S3');
save_fig(fig_abstract(D),         outDir, 'Graphical_Abstract');
fprintf('All figures are in %s\n', outDir);
end

% ======================================================================= block diagrams
function f = fig_design()
[f, a] = canvas(183, 66); K = colours();
ttl = {'1  Data and audit','2  Partition and training','3  Strata from the audit','4  Questions answered'}; x = [1 50 99 141]; c = [K.blue; K.green; K.copy; K.ink];
for i = 1:4, txt(x(i), 62.5, ttl{i}, 'Parent', a, 'FontSize', 9, 'FontWeight', 'bold', 'Color', c(i,:)); end
box_(a, [1 43.5 40 13.5], {'{\bfInternal collection}','3,264 images, 4 classes','2,870 pixel-unique'}, K.blue);
box_(a, [1 24.5 40 13.5], {'{\bfOverlap audit}','SHA-256, pixel hash,','pHash, cross-correlation'}, K.blue);
box_(a, [1 5.5 40 13.5], {'{\bfExternal test sets}','BRISC, 1,000 images','BDNeuro-MRI, 889 images'}, K.blue);
box_(a, [50 43.5 40 13.5], {'{\bfTraining}  2,285','{\bfValidation}  490','{\bfTest}  489'}, K.green);
box_(a, [50 24.5 40 13.5], {'{\bfAdaptive Attention}','on EfficientNet-B0','(Fig. 2)'}, K.green);
box_(a, [50 5.5 40 13.5], {'{\bfComparators}','channel, spatial, CBAM, B0,','ResNet50, GoogLeNet, VGG16'}, K.grey);
box_(a, [98.5 45 34 10.5], {'{\bfCopy}','pixel-identical in training'}, K.copy);
box_(a, [98.5 26 34 10.5], {'{\bfNear match}','pHash \leq 5 or NCC \geq 0.98'}, K.copy);
box_(a, [98.5 7 34 10.5], {'{\bfClean}','no match in training'}, K.copy);
q = {{'{\bfQ1}  Internal accuracy','by stratum (Section 5.2)'},{'{\bfQ2}  External accuracy','by stratum (Section 5.3)'},{'{\bfQ3}  Role of the gate and of','preprocessing (Section 5.4)'},{'{\bfQ4}  Faithfulness of the','evidence maps (Section 5.5)'}}; yq = [46 32.7 19.4 6];
for i = 1:4, box_(a, [141 yq(i) 41 10.5], q{i}, K.grey); end
arrow_(a, [21 43.5; 21 38]); arrow_(a, [21 19; 21 24.5]); arrow_(a, [41 50.2; 50 50.2]); arrow_(a, [70 43.5; 70 38]); arrow_(a, [70 19; 70 24.5]);
plot(a, [90 94], [31.2 31.2], 'Color', K.ink, 'LineWidth', .7);
for y = [50.2 31.2 12.2], arrow_(a, [94 31.2; 94 y; 98.5 y]); plot(a, [132.5 136.5], [y y], 'Color', K.ink, 'LineWidth', .7); end
plot(a, [136.5 136.5], [yq(4)+5.2 yq(1)+5.2], 'Color', K.ink, 'LineWidth', .7);
for i = 1:4, arrow_(a, [136.5 yq(i)+5.2; 141 yq(i)+5.2]); end
end

function f = fig_architecture()
[f, a] = canvas(180, 74); K = colours();
rectangle('Parent', a, 'Position', [53 3 90 63], 'Curvature', .04, 'LineStyle', '--', 'EdgeColor', K.grey, 'LineWidth', .6);
txt(98, 69.5, 'Adaptive Attention module', 'Parent', a, 'FontSize', 9, 'FontWeight', 'bold', 'HorizontalAlignment', 'center', 'Color', K.ink);
box_(a, [0.5 28.5 18 14], {'MRI slice','224\times224\times3'}, K.grey); box_(a, [23 28.5 23 14], {'EfficientNet-B0','backbone','(ImageNet)'}, K.grey);
note(a, 34.5, 23.5, {'output','7\times7\times1280'}); note(a, 48.3, 38, {'F'});
y = [54.5 38.5 21.5 5]; h = [9 12 12 12]; c = {K.grey, K.blue, K.green, K.copy};
t = {{'{\bfIdentity branch}   F unchanged'}, {'{\bfChannel branch}   F_c = M_c(F) \otimes F','avg + max pool, shared MLP (1280-80-1280), \sigma'}, {'{\bfSpatial branch}   F_s = M_s(F) \otimes F','channel avg + max, 7\times7 convolution, \sigma'}, {'{\bfGating network}','global avg pool, MLP (1280-80-3), softmax'}};
for i = 1:4, box_(a, [57 y(i) 62 h(i)], t{i}, c{i}); arrow_(a, [50.5 35.5; 50.5 y(i)+h(i)/2; 57 y(i)+h(i)/2]); end
arrow_(a, [18.5 35.5; 23 35.5]); plot(a, [46 50.5], [35.5 35.5], 'Color', K.ink, 'LineWidth', .7);
m = y(1:3) + h(1:3)/2; g = {'\alpha','\beta','\gamma'}; xm = 125.5;
plot(a, [119 131.5 131.5], [11 11 m(1)-5.5], 'Color', K.copy, 'LineWidth', .8);
for i = 1:3
    arrow_(a, [119 m(i); xm-2 m(i)]); ring(a, xm, m(i), 'x'); arrow_(a, [131.5 m(i)-5.5; xm m(i)-5.5; xm m(i)-2], K.copy);
    txt(xm-2.6, m(i)-4.2, g{i}, 'Parent', a, 'FontSize', 8, 'Color', K.copy, 'HorizontalAlignment', 'center');
end
ring(a, 138, m(2), '+'); arrow_(a, [xm+2 m(1); 138 m(1); 138 m(2)+2]); arrow_(a, [xm+2 m(2); 136 m(2)]); arrow_(a, [xm+2 m(3); 138 m(3); 138 m(2)-2]);
arrow_(a, [140 m(2); 149 m(2)]); note(a, 146, m(2)+2.6, {'F_{out}'});
box_(a, [149 m(2)-15 30 30], {'{\bfClassifier}','global avg pool','FC 256, BN, ReLU','dropout 0.5','FC 4, softmax'}, K.purple); arrow_(a, [164 m(2)-15; 164 m(2)-19.5]); note(a, 164, m(2)-23.5, {'glioma, meningioma,','no tumour, pituitary'});
end

function f = fig_abstract(D)
[f, a] = canvas(130, 60); K = colours(); t = {'1  Collections share images','2  Adaptive Attention','3  Accuracy by overlap'}; x = [2 47 88];
for i = 1:3, txt(x(i), 56.6, t{i}, 'Parent', a, 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', K.ink); end
txt(2, 50, {'Test images that are exact copies','of internal training images (top) or','of any internal image (below)'}, 'Parent', a, 'FontSize', 7, 'Color', K.ink);
s = 100 * [mean(D.stratum(D.isTest == 1) == 1), sum(sum(D.extCopy(:,:,1))) / sum(sum(D.extAll(:,:,1))), sum(sum(D.extCopy(:,:,2))) / sum(sum(D.extAll(:,:,2)))]; n = {'Internal test','BRISC','BDNeuro-MRI'};
for i = 1:3
    y = 36.5 - (i-1) * 10.5; txt(2, y+4.6, n{i}, 'Parent', a, 'FontSize', 7, 'Color', K.ink);
    patch([2 38 38 2], y + [-1 -1 2.6 2.6], [.90 .92 .93], 'EdgeColor', 'none', 'Parent', a); patch(2 + [0 1 1 0] * 36 * s(i) / 100, y + [-1 -1 2.6 2.6], K.copy, 'EdgeColor', 'none', 'Parent', a);
    txt(3 + 36 * s(i) / 100, y + .8, sprintf('%.1f%%', s(i)), 'Parent', a, 'FontSize', 7, 'FontWeight', 'bold', 'Color', K.ink);
end
box_(a, [47.6 46.6 34 5.4], {'EfficientNet-B0 features'}, K.grey, 7); g = mean(D.gate, 1); xb = [47.6 59.2 70.8]; b = {'Identity','Channel','Spatial'};
for i = 1:3, box_(a, [xb(i) 33 10.8 8.4], {b{i}, sprintf('%.2f', g(i))}, K.green, 7); arrow_(a, [64.6 46.6; xb(i)+5.4 41.4]); arrow_(a, [xb(i)+5.4 33; xb(i)+5.4 28.4]); end
box_(a, [47.6 20.6 34 7.8], {'Gate-weighted sum per image','(mean weights shown)'}, K.green, 7); arrow_(a, [64.6 20.6; 64.6 16.4]); box_(a, [47.6 9 34 7.4], {'Glioma, meningioma,','pituitary, no tumour'}, K.grey, 7);
[C, N] = by_collection(D); lab = {{'Internal','held-out'},{'BRISC'},{'BDNeuro-','MRI'}}; X = @(v) 101 + (v - 68) / 33.6 * 26.5; Y = @(v) 19 + (v + .5) / 3 * 33.5;
for v = 70:10:100, plot(a, X([v v]), [19 52.5], 'Color', [.87 .87 .87], 'LineWidth', .4); txt(X(v), 17, num2str(v), 'Parent', a, 'FontSize', 7, 'HorizontalAlignment', 'center'); end
plot(a, [101 101 127.5], [52.5 19 19], 'k', 'LineWidth', .6); txt(112, 13.4, 'Accuracy (%), 95% interval', 'Parent', a, 'FontSize', 7, 'HorizontalAlignment', 'center');
for r = 1:3
    txt(100, Y(3-r), lab{r}, 'Parent', a, 'FontSize', 7, 'HorizontalAlignment', 'right');
    for k = 1:3, if N(r,k) > 1, w = wilson(C(r,k), N(r,k)); yy = Y(3 - r + .24 * (2-k)); plot(a, X(w(2:3)), [yy yy], 'Color', K.st(k,:), 'LineWidth', .9); mark(a, X(w(1)), yy, k, 4); end, end
end
xk = [88.5 99 117.5]; L = {'Copy','Near match','Clean'}; for k = 1:3, mark(a, xk(k), 9.2, k, 4); txt(xk(k)+1.8, 9.2, L{k}, 'Parent', a, 'FontSize', 7, 'Color', K.ink); end
txt(65, 3, 'Copies score 97 to 100%, but images without a match score 94 to 96% in all three collections', 'Parent', a, 'FontSize', 7.5, 'FontWeight', 'bold', 'HorizontalAlignment', 'center', 'Color', K.ink);
end

% ======================================================================= charts
function f = fig_strata(D)
[f, a] = chart(90, 52, [.20 .19 .66 .66]); K = colours(); N = names();
for c = 1:4
    n = arrayfun(@(k) sum(D.trueClass == c & D.stratum == k), 1:3); s = 100 * n / sum(n); x = 0;
    for k = 1:3
        patch(x + [0 s(k) s(k) 0], c + [-.31 -.31 .31 .31], K.st(k,:), 'EdgeColor', 'w', 'Parent', a);
        if s(k) > 9, txt(x + s(k)/2, c, num2str(n(k)), 'Parent', a, 'FontSize', 7.5, 'HorizontalAlignment', 'center', 'Color', [1 1 1] * (k ~= 2)); end
        x = x + s(k);
    end
    txt(102, c, sprintf('n = %d', sum(n)), 'Parent', a, 'FontSize', 7.5);
end
set(a, 'YDir', 'reverse', 'YTick', 1:4, 'YTickLabel', N, 'XLim', [0 100], 'YLim', [.5 4.5]); xlabel(a, 'Share of held-out images (%)'); key(f, a, 1);
end

function f = fig_models(D)
[f, a] = chart(90, 70, [.27 .15 .69 .73]); T = D.isTest == 1; y = D.trueClass(T); s = D.stratum(T); m = cellstr_(D.modelNames);
grid_x(a, 86:2:100, [.5 4.5]);
for i = 1:4
    for k = 1:3, q = s == k; interval(a, sum(D.testPredictions(q,i) == y(q)), sum(q), i + (k-2) * .24, k); end
    if i > 1, plot(a, [86 100.6], [i i] - .5, 'Color', [.87 .87 .87]); end
end
set(a, 'YDir', 'reverse', 'YTick', 1:4, 'YTickLabel', m, 'XLim', [86 100.6], 'XTick', 86:2:100, 'YLim', [.5 4.5]); xlabel(a, 'Test accuracy (%), 95% interval'); key(f, a, 2);
end

function f = fig_collections(D)
[f, a] = chart(90, 66, [.24 .16 .58 .71]); [C, N] = by_collection(D); grid_x(a, 70:5:100, [.5 3.5]);
for r = 1:3
    for k = 1:3, if N(r,k) > 1, y = r + (k-2) * .26; interval(a, C(r,k), N(r,k), y, k); txt(102, y, sprintf('%d/%d', C(r,k), N(r,k)), 'Parent', a, 'FontSize', 7.5); end, end
    if r > 1, plot(a, [68 100.8], [r r] - .5, 'Color', [.87 .87 .87]); end
end
set(a, 'YDir', 'reverse', 'YTick', 1:3, 'YTickLabel', {'Internal held-out','BRISC','BDNeuro-MRI'}, 'XLim', [68 100.8], 'XTick', 70:5:100, 'YLim', [.5 3.5]); xlabel(a, 'Accuracy (%), 95% interval'); key(f, a, 2);
end

function f = fig_confusion(D)
T = D.isTest == 1; y = D.trueClass(T); p = D.predicted(T); k = D.stratum(T) == 3;
M = {matrix_(y, p), D.extAll(:,:,1), D.extAll(:,:,2); matrix_(y(k), p(k)), D.extNoMatch(:,:,1), D.extNoMatch(:,:,2)};
f = matrices(M, {'Internal test, all images','BRISC, all images','BDNeuro-MRI, all images'; 'Internal test, clean images','BRISC, no match','BDNeuro-MRI, no match'}, 183, 128);
end

function f = fig_confusion_others(D)
y = D.trueClass(D.isTest == 1); n = cellstr_(D.modelNames); M = cell(1,3); for i = 1:3, M{i} = matrix_(y, D.testPredictions(:,i+1)); end
f = matrices(M, n(2:4), 183, 70);
end

function f = fig_gate(D)
[f, a] = chart(90, 64, [.13 .11 .84 .76]); c = [.42 .42 .42; .122 .353 .549; .106 .431 .325];
for k = 1:4
    for b = 1:3
        q = quant(D.gate(D.trueClass == k, b), [5 25 50 75 95]); x = k + (b-2) * .26;
        plot(a, [x x], q([1 5]), 'Color', c(b,:), 'LineWidth', .9); patch(x + [-1 1 1 -1] * .095, q([2 2 4 4]), c(b,:), 'EdgeColor', c(b,:), 'Parent', a); plot(a, x + [-1 1] * .095, q([3 3]), 'w', 'LineWidth', 1.6);
    end
end
set(a, 'XTick', 1:4, 'XTickLabel', names(), 'XLim', [.5 4.5], 'YLim', [0 1]); ylabel(a, 'Gate weight'); legend_(f, {'Identity','Channel','Spatial'}, c, {'s','s','s'});
end

function f = fig_probes(D)
[f, a] = chart(90, 70, [.34 .15 .62 .82]); K = colours(); grid_x(a, [], []); y = 0; tick = []; lab = {}; S = {'Gate setting', cellstr_(D.gateNames), D.gateClean, K.st(3,:), 'o'; 'Resizing kernel', cellstr_(D.resizeNames), D.resizeClean, K.purple, 's'};
for g = 1:2
    txt(82, y - .15, S{g,1}, 'Parent', a, 'FontSize', 8, 'FontWeight', 'bold'); y = y + .85;
    for i = 1:numel(S{g,2})
        w = wilson(S{g,3}(i,1), S{g,3}(i,2)); bar_(a, w, y, S{g,4}); plot(a, w(1), y, S{g,5}, 'MarkerSize', 4.5, 'MarkerFaceColor', S{g,4}, 'MarkerEdgeColor', 'w');
        tick(end+1) = y; lab{end+1} = [S{g,2}{i} repmat('*', 1, i == 1)]; if g == 1 && i == 1, ref = w(1); end, y = y + .8; %#ok<AGROW>
    end
    y = y + .45;
end
plot(a, [ref ref], [-.7 y-.3], '--', 'Color', [.42 .42 .42], 'LineWidth', .6); set(a, 'YDir', 'reverse', 'YTick', tick, 'YTickLabel', lab, 'YLim', [-.7 y-.3], 'XLim', [80.8 97], 'XTick', 82:2:96); xlabel(a, 'Clean held-out accuracy (%), 95% interval');
end

function f = fig_occlusion(D)
[f, a] = chart(90, 62, [.14 .12 .83 .70]); K = colours(); y = D.trueClass(D.isTest == 1); o = [0 1 2 4 3]; c = [K.st(1,:); .42 .42 .42; K.st(3,:)]; m = {'s','d','o'}; seed(42);
for v = 0:.1:.6, plot(a, [.5 5.5], [v v], 'Color', [.93 .93 .93]); end
for j = 1:3
    for i = 1:5
        if i == 1, v = D.occlusion(:,j); else, v = D.occlusion(y == o(i), j); end
        n = numel(v); B = mean(reshape(v(randi(n, n, 4000)), n, 4000), 1); q = quant(B(:), [2.5 97.5]); x = i + (j-2) * .22;
        plot(a, [x x], q, 'Color', c(j,:), 'LineWidth', 1.1); plot(a, x, mean(v), m{j}, 'MarkerSize', 4.5, 'MarkerFaceColor', c(j,:), 'MarkerEdgeColor', 'w');
    end
end
plot(a, [1.5 1.5], [-.02 .66], 'Color', [.87 .87 .87]); set(a, 'XTick', 1:5, 'XTickLabel', {'All','Glioma','Meningioma','Pituitary','No tumour'}, 'XLim', [.5 5.5], 'YLim', [-.02 .66], 'YTick', 0:.1:.6); ylabel(a, 'Fall in class probability');
legend_(f, {'Highest evidence','Random (head)','Lowest evidence'}, c, m);
end

function f = fig_benchmark(D)
[f, a] = chart(132, 66, [.20 .16 .64 .80]); K = colours(); B = D.bench; grid_x(a, 70:5:100, [.5 8.5]);
for i = 1:8, bar_(a, [B(i,1) B(i,1)-B(i,2) B(i,1)+B(i,2)], i, K.st(3,:)); plot(a, B(i,1), i, 'o', 'MarkerSize', 5, 'MarkerFaceColor', K.st(3,:), 'MarkerEdgeColor', 'w'); txt(100.8, i, sprintf('%.2f \\pm %.2f', B(i,1), B(i,2)), 'Parent', a, 'FontSize', 7.5); end
set(a, 'YDir', 'reverse', 'YTick', 1:8, 'YTickLabel', cellstr_(D.benchNames), 'XLim', [68 100], 'XTick', 70:5:100, 'YLim', [.5 8.5]); xlabel(a, 'Test accuracy (%), mean and standard deviation of five runs');
end

% ======================================================================= Grad-CAM
function f = fig_gradcam(D)
[f, a] = canvas(183, 128); N = {'Glioma','Meningioma','Pituitary','No tumour'}; P = {'Axial','Coronal','Sagittal'}; s = 26; x0 = 7;
for r = 1:4
    txt(3.5, 121 - (r-.5) * (s+1), N{r}, 'Parent', a, 'FontSize', 8.5, 'Rotation', 90, 'HorizontalAlignment', 'center');
    for c = 1:3
        i = (r-1) * 3 + c; x = x0 + (c-1) * 2 * (s+1); y = 121 - r * (s+1) + 1;
        put(f, gray3(D.images9(:,:,i)), [x y s s], 183, 128); put(f, overlay(D.images9(:,:,i), D.cam9(:,:,i)), [x+s+1 y s s], 183, 128);
        if r == 1, txt(x + s + .5, 126, P{c}, 'Parent', a, 'FontSize', 8.5, 'FontWeight', 'bold', 'HorizontalAlignment', 'center'); txt(x + s/2, 122.6, 'slice', 'Parent', a, 'FontSize', 7.5, 'HorizontalAlignment', 'center'); txt(x + s*1.5 + 1, 122.6, 'evidence', 'Parent', a, 'FontSize', 7.5, 'HorizontalAlignment', 'center'); end
    end
end
b = axes('Parent', f, 'Units', 'normalized', 'Position', [.935 .30 .012 .45]); image(b, permute(inferno_(256), [1 3 2])); set(b, 'YDir', 'normal', 'XTick', [], 'YTick', 1:51:256, 'YTickLabel', {'0','0.2','0.4','0.6','0.8','1'}, 'YAxisLocation', 'right', 'FontName', 'Arial', 'FontSize', 7); ylabel(b, 'Relative Grad-CAM value', 'FontSize', 7.5);
end

function f = fig_gradcam_many(D)
A = cell(16, 12); N = {'Glioma','Meningioma','Pituitary','No tumour'};
for i = 1:96, r = 2 * floor((i-1) / 12) + 1; c = mod(i-1, 12) + 1; A{r,c} = gray3(D.imagesS3(:,:,i)); A{r+1,c} = overlay(D.imagesS3(:,:,i), D.camS3(:,:,i)); end
[f, a] = canvas(183, 234); put(f, cell2mat(A), [8 1 174 232], 183, 234);
for k = 1:4, txt(4, 233 - (k-.5) * 58, N{k}, 'Parent', a, 'FontSize', 8.5, 'Rotation', 90, 'HorizontalAlignment', 'center'); end
end

function R = overlay(I, C)
m = max(0, min(1, resize_map(C / max(C(:)), 224))); L = inferno_(256); k = 1 + round(m * 255); G = gray3(I); H = reshape(L(k(:), :), 224, 224, 3); R = uint8(.5 * double(G) + .5 * 255 * H);
end

function B = resize_map(A, n)
% bilinear enlargement with pixel centres aligned, edges held constant
m = size(A, 1); u = min(max(((1:n) - .5) * m / n + .5, 1), m); [X, Y] = meshgrid(u, u); B = interp2(double(A), X, Y, 'linear');
end

function G = gray3(I), G = repmat(uint8(I), [1 1 3]); end

function put(f, I, r, W, H)
b = axes('Parent', f, 'Units', 'normalized', 'Position', [r(1)/W r(2)/H r(3)/W r(4)/H]); image(b, I); axis(b, 'off'); set(b, 'XLim', [.5 size(I,2)+.5], 'YLim', [.5 size(I,1)+.5], 'YDir', 'reverse');
end

% ======================================================================= numbers
function w = wilson(k, n)
% accuracy and Wilson 95 % interval, in per cent
z = 1.959963984540054; p = k / n; d = 1 + z^2 / n; m = (p + z^2 / (2*n)) / d; h = z / d * sqrt(p * (1-p) / n + z^2 / (4*n^2)); w = 100 * [p, max(0, m - h), min(1, m + h)];
end

function M = matrix_(y, p), M = accumarray([y(:) p(:)], 1, [4 4]); end

function [C, N] = by_collection(D)
% correct and total images; rows internal held-out, BRISC, BDNeuro-MRI; columns copy, near match, clean
C = zeros(3); N = zeros(3); S = {D.extCopy, D.extNear, D.extNoMatch};
for k = 1:3
    q = D.stratum == k; C(1,k) = sum(D.predicted(q) == D.trueClass(q)); N(1,k) = sum(q);
    for e = 1:2, M = S{k}(:,:,e); C(1+e,k) = trace(M); N(1+e,k) = sum(M(:)); end
end
end

function q = quant(v, p)
% percentiles with linear interpolation between order statistics (as numpy.percentile)
v = sort(v(:)); n = numel(v); x = 1 + (n-1) * p(:).' / 100; l = floor(x); h = min(l + 1, n); q = v(l).' + (x - l) .* (v(h) - v(l)).';
end

function seed(s), if exist('OCTAVE_VERSION', 'builtin'), rand('twister', s); else, rng(s, 'twister'); end, end

% ======================================================================= drawing
function K = colours()
K.copy = [.706 .325 .039]; K.near = [.788 .604 .180]; K.clean = [.122 .353 .549]; K.st = [K.copy; K.near; K.clean]; K.ink = [.122 .161 .200]; K.blue = K.clean; K.green = [.106 .431 .325]; K.grey = [.42 .42 .42]; K.purple = [.416 .239 .561];
end

function N = names(), N = {'Glioma','Meningioma','No tumour','Pituitary'}; end

function c = cellstr_(x), if iscell(x), c = cellfun(@(s) strtrim(char(s)), x(:).', 'UniformOutput', false); else, c = cellstr(x).'; end, end

function f = figure_(w, h)
f = figure('Color', 'w', 'Visible', 'off', 'Units', 'centimeters', 'Position', [2 2 w/10 h/10], 'PaperUnits', 'centimeters', 'PaperSize', [w h]/10, 'PaperPosition', [0 0 w h]/10);
end

function [f, a] = canvas(w, h)
% drawing area in millimetres
f = figure_(w, h); a = axes('Parent', f, 'Units', 'normalized', 'Position', [0 0 1 1], 'XLim', [0 w], 'YLim', [0 h], 'Visible', 'off', 'FontName', 'Arial'); hold(a, 'on');
end

function [f, a] = chart(w, h, pos)
f = figure_(w, h); a = axes('Parent', f, 'Units', 'normalized', 'Position', pos, 'FontName', 'Arial', 'FontSize', 7.5, 'Box', 'off', 'TickDir', 'out', 'LineWidth', .6, 'Layer', 'top'); hold(a, 'on');
end

function box_(a, r, t, c, s)
if nargin < 5, s = 8; end
d = min(1, 2 / min(r(3:4))); rectangle('Parent', a, 'Position', r, 'Curvature', d * [r(4)/r(3) 1], 'FaceColor', 1 - .07 * (1 - c), 'EdgeColor', .75 * c, 'LineWidth', .6);
K = colours(); txt(r(1) + r(3)/2, r(2) + r(4)/2, t, 'Parent', a, 'FontSize', s, 'HorizontalAlignment', 'center', 'Color', K.ink);
end

function txt(varargin), text(varargin{:}, 'VerticalAlignment', 'middle', 'FontName', 'Arial'); end

function note(a, x, y, t), txt(x, y, t, 'Parent', a, 'FontSize', 7.2, 'HorizontalAlignment', 'center', 'Color', [.38 .38 .38]); end

function ring(a, x, y, s)
u = linspace(0, 2*pi, 60); patch(x + 2 * cos(u), y + 2 * sin(u), 'w', 'EdgeColor', 'k', 'LineWidth', .6, 'Parent', a); d = 1.1;
if s == '+', plot(a, x + [-d d], [y y], 'k', 'LineWidth', .7); plot(a, [x x], y + [-d d], 'k', 'LineWidth', .7); else, d = .8; plot(a, x + [-d d], y + [-d d], 'k', 'LineWidth', .7); plot(a, x + [-d d], y + [d -d], 'k', 'LineWidth', .7); end
end

function arrow_(a, P, c)
% line through the points P (one per row) with a filled head at the end
if nargin < 3, K = colours(); c = K.ink; end
e = P(end,:); u = e - P(end-1,:); u = u / norm(u); v = [-u(2) u(1)]; L = 1.8; H = [e; e - L*u + .65*v; e - L*u - .65*v]; Q = [P(1:end-1,:); e - .8*L*u];
plot(a, Q(:,1), Q(:,2), 'Color', c, 'LineWidth', .7); patch(H(:,1), H(:,2), c, 'EdgeColor', 'none', 'Parent', a);
end

function grid_x(a, v, y), for k = v, plot(a, [k k], y, 'Color', [.93 .93 .93], 'LineWidth', .5); end, end

function bar_(a, w, y, c)
plot(a, w(2:3), [y y], 'Color', c, 'LineWidth', 1.1); for x = w(2:3), plot(a, [x x], y + [-1 1] * .05, 'Color', c, 'LineWidth', 1.1); end
end

function mark(a, x, y, k, s)
K = colours(); m = {'s','d','o'}; plot(a, x, y, m{k}, 'MarkerSize', s, 'MarkerFaceColor', K.st(k,:), 'MarkerEdgeColor', K.st(k,:));
end

function interval(a, k, n, y, s), K = colours(); w = wilson(k, n); bar_(a, w, y, K.st(s,:)); mark(a, w(1), y, s, 4); end

function key(f, a, kind) %#ok<INUSL>
K = colours(); m = {'s','d','o'}; if kind == 1, m = {'s','s','s'}; end
legend_(f, {'Copy','Near match','Clean'}, K.st, m);
end

function legend_(f, t, c, m)
% one row of symbols and labels above the axes
b = axes('Parent', f, 'Units', 'normalized', 'Position', [0 .9 1 .1], 'XLim', [0 1], 'YLim', [0 1], 'Visible', 'off'); hold(b, 'on'); n = cellfun(@numel, t); q = get(f, 'Position'); u = .125 / q(3); w = n * u + .5 / q(3); x = (1 - sum(w)) / 2 + [0 cumsum(w(1:end-1))];
for i = 1:numel(t), plot(b, x(i), .5, m{i}, 'MarkerSize', 5, 'MarkerFaceColor', c(i,:), 'MarkerEdgeColor', c(i,:)); txt(x(i) + .15 / q(3), .5, t{i}, 'Parent', b, 'FontSize', 7.5); end
end

function f = matrices(M, T, w, h)
[R, C] = size(M); f = figure_(w, h); s = {'Glioma','Mening.','No tum.','Pituitary'}; B = blues_(256);
gw = .79 / C; gh = .92 / R;
for r = 1:R
    for c = 1:C
        X = M{r,c}; P = X ./ sum(X, 2); a = axes('Parent', f, 'Units', 'normalized', 'Position', [.085 + (c-1) * gw, 1 - r * gh + .045 * 2 / R - .01, gw * .95, gh - .155 * 2 / R]); hold(a, 'on');
        for i = 1:4, for j = 1:4, patch(j + [-.5 .5 .5 -.5], i + [-.5 -.5 .5 .5], B(1 + round(255 * P(i,j)), :), 'EdgeColor', 'none', 'Parent', a); txt(j, i, num2str(X(i,j)), 'Parent', a, 'FontSize', 8, 'HorizontalAlignment', 'center', 'Color', [1 1 1] * (P(i,j) > .55) + [.12 .16 .2] * (P(i,j) <= .55)); end, end
        set(a, 'YDir', 'reverse', 'XLim', [.5 4.5], 'YLim', [.5 4.5], 'XTick', 1:4, 'XTickLabel', s, 'YTick', 1:4, 'YTickLabel', s, 'TickLength', [0 0], 'FontName', 'Arial', 'FontSize', 7); if c > 1, set(a, 'YTickLabel', {}); end
        title(a, {T{r,c}, sprintf('n = %d, accuracy %.1f%%', sum(X(:)), 100 * trace(X) / sum(X(:)))}, 'FontSize', 8, 'FontWeight', 'normal');
        if c == 1, ylabel(a, 'True class', 'FontSize', 8); end, if r == R, xlabel(a, 'Predicted class', 'FontSize', 8); end
    end
end
b = axes('Parent', f, 'Units', 'normalized', 'Position', [.90 .22 .018 .60]); image(b, permute(B, [1 3 2])); set(b, 'YDir', 'normal', 'XTick', [], 'YTick', 1:51:256, 'YTickLabel', {'0','20','40','60','80','100'}, 'YAxisLocation', 'right', 'FontName', 'Arial', 'FontSize', 7); ylabel(b, 'Share of the true class (%)', 'FontSize', 7.5);
end

function L = blues_(n)
P = [247 251 255; 222 235 247; 198 219 239; 158 202 225; 107 174 214; 66 146 198; 33 113 181; 8 81 156; 8 48 107] / 255; L = interp1(linspace(0, 1, 9), P, linspace(0, 1, n));
end

function L = inferno_(n)
P = [0 0 4; 22 11 57; 66 10 104; 106 23 110; 147 38 103; 188 55 84; 221 81 58; 243 120 25; 252 165 10; 246 215 70; 252 255 164] / 255; L = interp1(linspace(0, 1, 11), P, linspace(0, 1, n));
end

function save_fig(f, d, name)
p = fullfile(d, name); fprintf('%s\n', name);
if exist('OCTAVE_VERSION', 'builtin')
    print(f, [p '.png'], '-dpng', '-r300'); print(f, [p '.svg'], '-dsvg');
else
    exportgraphics(f, [p '.pdf'], 'ContentType', 'vector'); exportgraphics(f, [p '.png'], 'Resolution', 600);
    try, exportgraphics(f, [p '.svg']); catch, print(f, [p '.svg'], '-dsvg', '-painters'); end   % SVG in exportgraphics needs R2025a
end
close(f);
end
