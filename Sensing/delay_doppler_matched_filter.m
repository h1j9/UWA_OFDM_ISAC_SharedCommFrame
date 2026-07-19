function result = delay_doppler_matched_filter(yStack, dSense, ...
    tauGridSec, dopplerGridHz, ofdmParams, numTargets, options)
%DELAY_DOPPLER_MATCHED_FILTER 分块 ICI-aware 多符号二维匹配滤波。
%
% 仅缓存 (Nc*M) x Ntau 的部分时延原子库。每个 Doppler、每个 tau
% block 的完整原子在扫描时临时生成，不创建完整四维感知字典。
% options.includeIntraSymbolDoppler=false 可生成忽略符号内 ICI 的基线。

    if nargin < 7
        options = struct;
    end
    if ~isfield(options, 'atomBlockSize'), options.atomBlockSize = 16; end
    if ~isfield(options, 'nmsTauBins'), options.nmsTauBins = 2; end
    if ~isfield(options, 'nmsDopplerBins'), options.nmsDopplerBins = 2; end
    if ~isfield(options, 'includeIntraSymbolDoppler')
        options.includeIntraSymbolDoppler = true;
    end
    if ~isfield(options, 'verbose'), options.verbose = true; end

    yStack = yStack(:);
    tauGridSec = tauGridSec(:);
    dopplerGridHz = dopplerGridHz(:);
    Nc = ofdmParams.Nc;
    numSensingSymbols = size(dSense, 2);
    numDelayGrid = numel(tauGridSec);
    numDopplerGrid = numel(dopplerGridHz);
    if numel(yStack) ~= Nc * numSensingSymbols
        error('delay_doppler_matched_filter:ObservationSizeMismatch', ...
            'yStack 长度必须等于 Nc*numSensingSymbols。');
    end

    [delayAtomBank, delayAtomEnergy] = ...
        build_ici_aware_delay_atom_bank(dSense, tauGridSec, ...
        ofdmParams, options.atomBlockSize);
    sampleIndex = (0:Nc - 1).';
    symbolIndex = 0:numSensingSymbols - 1;
    if options.includeIntraSymbolDoppler
        phaseTimeSec = sampleIndex * ofdmParams.Ts + ...
            symbolIndex * ofdmParams.TsymSec;
    else
        phaseTimeSec = ones(Nc, 1) * ...
            (symbolIndex * ofdmParams.TsymSec);
    end
    phaseTimeStack = phaseTimeSec(:);
    receivedEnergy = norm(yStack)^2;
    matchMap = zeros(numDelayGrid, numDopplerGrid);

    for dopplerIndex = 1:numDopplerGrid
        dopplerPhaseStack = exp(1j * 2 * pi * ...
            dopplerGridHz(dopplerIndex) * phaseTimeStack);
        for blockStart = 1:options.atomBlockSize:numDelayGrid
            blockEnd = min(blockStart + options.atomBlockSize - 1, ...
                numDelayGrid);
            blockIndex = blockStart:blockEnd;
            candidateAtoms = dopplerPhaseStack .* ...
                delayAtomBank(:, blockIndex);
            correlation = candidateAtoms' * yStack;
            denominator = delayAtomEnergy(blockIndex) * receivedEnergy;
            matchMap(blockIndex, dopplerIndex) = ...
                abs(correlation(:)).^2 ./ max(denominator, eps);
        end
    end

    [selectedPeakIndices, delayIndices, dopplerIndices] = ...
        estimate_peaks_2d_nms(matchMap, numTargets, ...
        options.nmsTauBins, options.nmsDopplerBins);
    estimatedDelay = tauGridSec(delayIndices);
    estimatedDoppler = dopplerGridHz(dopplerIndices);

    selectedAtoms = complex(zeros(Nc * numSensingSymbols, numTargets));
    for targetIndex = 1:numTargets
        dopplerPhaseStack = exp(1j * 2 * pi * ...
            estimatedDoppler(targetIndex) * phaseTimeStack);
        selectedAtoms(:, targetIndex) = dopplerPhaseStack .* ...
            delayAtomBank(:, delayIndices(targetIndex));
    end
    normalMatrix = selectedAtoms' * selectedAtoms;
    regularization = 1e-10 * real(trace(normalMatrix)) / numTargets;
    estimatedGain = (normalMatrix + regularization * eye(numTargets)) \ ...
        (selectedAtoms' * yStack);
    yReconstructed = selectedAtoms * estimatedGain;

    if options.verbose
        fprintf(['Matched filter used a delay-only bank plus on-demand ' ...
            'Doppler/tau-block scanning; no full dictionary was built.\n']);
    end
    result.matchMap = matchMap;
    result.tauGridSec = tauGridSec;
    result.dopplerGridHz = dopplerGridHz;
    result.estimatedDelay = estimatedDelay;
    result.estimatedDoppler = estimatedDoppler;
    result.estimatedGain = estimatedGain;
    result.selectedPeakIndices = selectedPeakIndices;
    result.delayIndices = delayIndices;
    result.dopplerIndices = dopplerIndices;
    result.selectedAtoms = selectedAtoms;
    result.yReconstructed = yReconstructed;
    result.includeIntraSymbolDoppler = ...
        options.includeIntraSymbolDoppler;
end
