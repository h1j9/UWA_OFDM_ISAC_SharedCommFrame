function result = ici_aware_2d_omp(yStack, dSense, tauGridSec, ...
    dopplerGridHz, ofdmParams, sparsity, options)
%ICI_AWARE_2D_OMP 多符号、多目标感知专用的 ICI-aware 2D-OMP。
%
% 与通信导频 OMP 完全独立。每轮按 Doppler 和 tau block 扫描归一化
% 相关峰，选中后缓存一个完整原子、执行联合正则 LS、更新残差，并屏蔽
% 该峰周围的 delay-Doppler 邻域。

    if nargin < 7
        options = struct;
    end
    if ~isfield(options, 'atomBlockSize'), options.atomBlockSize = 16; end
    if ~isfield(options, 'nmsTauBins'), options.nmsTauBins = 2; end
    if ~isfield(options, 'nmsDopplerBins'), options.nmsDopplerBins = 2; end
    if ~isfield(options, 'verbose'), options.verbose = true; end

    yStack = yStack(:);
    tauGridSec = tauGridSec(:);
    dopplerGridHz = dopplerGridHz(:);
    Nc = ofdmParams.Nc;
    numSensingSymbols = size(dSense, 2);
    numDelayGrid = numel(tauGridSec);
    numDopplerGrid = numel(dopplerGridHz);
    validateattributes(sparsity, {'numeric'}, ...
        {'scalar', 'integer', 'positive', '<=', numDelayGrid * numDopplerGrid});
    if numel(yStack) ~= Nc * numSensingSymbols
        error('ici_aware_2d_omp:ObservationSizeMismatch', ...
            'yStack 长度必须等于 Nc*numSensingSymbols。');
    end

    [delayAtomBank, delayAtomEnergy] = ...
        build_ici_aware_delay_atom_bank(dSense, tauGridSec, ...
        ofdmParams, options.atomBlockSize);
    sampleIndex = (0:Nc - 1).';
    symbolIndex = 0:numSensingSymbols - 1;
    absoluteTimeSec = sampleIndex * ofdmParams.Ts + ...
        symbolIndex * ofdmParams.TsymSec;
    absoluteTimeStack = absoluteTimeSec(:);

    residual = yStack;
    residualNormHistory = zeros(sparsity + 1, 1);
    residualNormHistory(1) = norm(residual);
    selectedAtoms = complex(zeros(Nc * numSensingSymbols, sparsity));
    delayIndices = zeros(sparsity, 1);
    dopplerIndices = zeros(sparsity, 1);
    selectedPeakIndices = zeros(sparsity, 1);
    availableMask = true(numDelayGrid, numDopplerGrid);

    for iteration = 1:sparsity
        correlationMap = -Inf(numDelayGrid, numDopplerGrid);
        for dopplerIndex = 1:numDopplerGrid
            dopplerPhaseStack = exp(1j * 2 * pi * ...
                dopplerGridHz(dopplerIndex) * absoluteTimeStack);
            for blockStart = 1:options.atomBlockSize:numDelayGrid
                blockEnd = min(blockStart + options.atomBlockSize - 1, ...
                    numDelayGrid);
                blockIndex = blockStart:blockEnd;
                candidateAtoms = dopplerPhaseStack .* ...
                    delayAtomBank(:, blockIndex);
                correlation = abs(candidateAtoms' * residual) ./ ...
                    sqrt(delayAtomEnergy(blockIndex));
                blockAvailable = availableMask(blockIndex, dopplerIndex);
                blockCorrelation = correlation(:);
                blockCorrelation(~blockAvailable) = -Inf;
                correlationMap(blockIndex, dopplerIndex) = blockCorrelation;
            end
        end

        [maximumCorrelation, selectedLinearIndex] = max(correlationMap(:));
        if ~isfinite(maximumCorrelation)
            error('ici_aware_2d_omp:NoCandidate', ...
                '邻域屏蔽后没有可用的 delay-Doppler 候选。');
        end
        [delayIndex, dopplerIndex] = ind2sub(size(correlationMap), ...
            selectedLinearIndex);
        delayIndices(iteration) = delayIndex;
        dopplerIndices(iteration) = dopplerIndex;
        selectedPeakIndices(iteration) = selectedLinearIndex;

        dopplerPhaseStack = exp(1j * 2 * pi * ...
            dopplerGridHz(dopplerIndex) * absoluteTimeStack);
        selectedAtoms(:, iteration) = dopplerPhaseStack .* ...
            delayAtomBank(:, delayIndex);
        activeAtoms = selectedAtoms(:, 1:iteration);
        normalMatrix = activeAtoms' * activeAtoms;
        regularization = 1e-10 * real(trace(normalMatrix)) / iteration;
        estimatedGain = (normalMatrix + regularization * eye(iteration)) \ ...
            (activeAtoms' * yStack);
        yReconstructed = activeAtoms * estimatedGain;
        residual = yStack - yReconstructed;
        residualNormHistory(iteration + 1) = norm(residual);

        delayRange = max(1, delayIndex - options.nmsTauBins): ...
            min(numDelayGrid, delayIndex + options.nmsTauBins);
        dopplerRange = max(1, dopplerIndex - options.nmsDopplerBins): ...
            min(numDopplerGrid, dopplerIndex + options.nmsDopplerBins);
        availableMask(delayRange, dopplerRange) = false;
    end

    if options.verbose
        fprintf(['ICI-aware 2D-OMP scanned atoms on demand and cached only ' ...
            '%d selected atoms.\n'], sparsity);
    end
    result.estimatedDelay = tauGridSec(delayIndices);
    result.estimatedDoppler = dopplerGridHz(dopplerIndices);
    result.estimatedGain = estimatedGain;
    result.selectedPeakIndices = selectedPeakIndices;
    result.delayIndices = delayIndices;
    result.dopplerIndices = dopplerIndices;
    result.selectedAtoms = selectedAtoms;
    result.residual = residual;
    result.residualNormHistory = residualNormHistory;
    result.yReconstructed = yReconstructed;
end
