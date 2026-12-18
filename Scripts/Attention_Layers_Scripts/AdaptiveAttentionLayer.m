classdef AdaptiveAttentionLayer < nnet.layer.Layer & nnet.layer.Formattable
    % AdaptiveAttentionLayer
    % Input-dependent fusion of original, channel-attended, and
    % spatial-attended feature maps.
    %
    % Designed for MATLAB dlnetwork.
    % Input/output format: SSCB.

    properties
        ReductionRatio = 16
        KernelSize = 7
    end

    properties (Learnable)
        Wc1
        bc1
        Wc2
        bc2
        Ws
        bs
        Wg1
        bg1
        Wg2
        bg2
    end

    methods
        function layer = AdaptiveAttentionLayer(r,k,name)

            if nargin < 1 || isempty(r)
                r = 16;
            end

            if nargin < 2 || isempty(k)
                k = 7;
            end

            if nargin < 3 || isempty(name)
                name = "adaptive_attention";
            end

            validateattributes(r,{'numeric'}, ...
                {'scalar','integer','positive'});

            validateattributes(k,{'numeric'}, ...
                {'scalar','integer','positive','odd'});

            layer.Name = char(name);
            layer.Description = ...
                'Input-dependent adaptive channel-spatial attention';

            layer.ReductionRatio = r;
            layer.KernelSize = k;
        end

        function layer = initialize(layer,layout)

            cDim = finddim(layout,'C');
            C = layout.Size(cDim);

            H = max(1,ceil(C/layer.ReductionRatio));
            G = max(8,ceil(C/layer.ReductionRatio));

            k = layer.KernelSize;

            % Channel-attention MLP.
            layer.Wc1 = single(randn(H,C)*sqrt(2/C));
            layer.bc1 = zeros(H,1,'single');

            layer.Wc2 = single(randn(C,H)*sqrt(2/H));
            layer.bc2 = zeros(C,1,'single');

            % Spatial-attention convolution.
            layer.Ws = single(randn(k,k,2,1)*0.01);
            layer.bs = zeros(1,1,1,1,'single');

            % Adaptive gating network.
            layer.Wg1 = single(randn(G,C)*sqrt(2/C));
            layer.bg1 = zeros(G,1,'single');

            layer.Wg2 = single(randn(3,G)*sqrt(2/G));
            layer.bg2 = zeros(3,1,'single');
        end

        function Z = forward(layer,X)
            Z = adaptiveForward(layer,X);
        end

        function Z = predict(layer,X)
            Z = adaptiveForward(layer,X);
        end
    end
end


function Z = adaptiveForward(layer,X)

    % Remove input labels for internal tensor operations.
    X = stripdims(X);

    sx = size(X);

    if numel(sx) < 4
        sx(end+1:4) = 1;
    end

    Hx = sx(1);
    Wx = sx(2);
    C  = sx(3);
    B  = sx(4);

    if Hx < 1 || Wx < 1 || C < 1 || B < 1
        error('AdaptiveAttentionLayer:InvalidInputSize', ...
            'Input feature-map dimensions must be positive.');
    end

    %% Retrieve parameters without assuming their data type

    Wc1 = getParameter(layer.Wc1);
    bc1 = getParameter(layer.bc1);

    Wc2 = getParameter(layer.Wc2);
    bc2 = getParameter(layer.bc2);

    Ws = getParameter(layer.Ws);
    bs = getParameter(layer.bs);

    Wg1 = getParameter(layer.Wg1);
    bg1 = getParameter(layer.bg1);

    Wg2 = getParameter(layer.Wg2);
    bg2 = getParameter(layer.bg2);

    %% 1. Channel attention

    avgDesc = reshape(mean(X,[1 2]),C,B);

    maxDesc = reshape( ...
        max(max(X,[],1),[],2),C,B);

    avgHidden = max(Wc1*avgDesc + bc1,0);
    maxHidden = max(Wc1*maxDesc + bc1,0);

    channelLogits = ...
        Wc2*avgHidden + bc2 + ...
        Wc2*maxHidden + bc2;

    channelWeights = 1./(1 + exp(-channelLogits));

    channelWeights = reshape( ...
        channelWeights,1,1,C,B);

    Fc = X.*channelWeights;

    %% 2. Spatial attention

    avgSpatial = mean(X,3);
    maxSpatial = max(X,[],3);

    spatialInput = cat(3,avgSpatial,maxSpatial);

    padding = floor(layer.KernelSize/2);

    spatialLogits = dlconv( ...
        spatialInput,Ws,bs, ...
        'DataFormat','SSCB', ...
        'Padding',padding);

    spatialWeights = 1./(1 + exp(-spatialLogits));

    Fs = X.*spatialWeights;

    %% 3. Input-dependent adaptive gating

    gateDesc = reshape(mean(X,[1 2]),C,B);

    gateHidden = max(Wg1*gateDesc + bg1,0);

    gateLogits = Wg2*gateHidden + bg2;

    % Numerically stable softmax across the three branches.
    gateLogits = gateLogits - max(gateLogits,[],1);

    gateExp = exp(gateLogits);

    gates = gateExp./sum(gateExp,1);

    alpha = reshape(gates(1,:),1,1,1,B);
    beta  = reshape(gates(2,:),1,1,1,B);
    gamma = reshape(gates(3,:),1,1,1,B);

    %% 4. Adaptive feature fusion

    Z = alpha.*X + beta.*Fc + gamma.*Fs;

    % Return formatted image feature maps.
    Z = dlarray(Z,'SSCB');

end


function P = getParameter(P)

    % Numeric parameters must be used directly.
    % Remove labels only when the parameter is a dlarray.
    if isa(P,'dlarray')
        P = stripdims(P);
    end

end