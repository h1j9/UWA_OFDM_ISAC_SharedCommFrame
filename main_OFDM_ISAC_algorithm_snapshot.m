%% UWA-OFDM-ISAC fixed-channel algorithm-level snapshot
% The pilot-only vector and the shared communication/sensing data vector
% form two algorithm-level observations under one fixed communication Htrue.

clear;
clc;
close all;
restoredefaultpath;

thisFile = mfilename('fullpath');
projectRoot = fileparts(thisFile);
addpath(projectRoot);
addpath(fullfile(projectRoot, 'Channel'));
addpath(fullfile(projectRoot, 'ChannelEstimation'));
addpath(fullfile(projectRoot, 'Communication'));
addpath(fullfile(projectRoot, 'Equalization'));
addpath(fullfile(projectRoot, 'Sensing'));

resultsDir = fullfile(projectRoot, 'Results', 'AlgorithmSnapshot');
if ~isfolder(resultsDir)
    mkdir(resultsDir);
end

%% 1. Reproducible system parameters
simulationMode = 'algorithm_level_snapshot';
performanceLabel = 'fixed-channel conditional performance';
randomSeed = 20260719;
rng(randomSeed, 'twister');

Nc = 512;
Ncp = 128;
fc = 8e3;
fs = 2e3;
deltaF = fs / Nc;
sampleIntervalSec = 1 / fs;
usefulSymbolDurationSec = Nc / fs;

modOrder = 4;
bitsPerQamSymbol = log2(modOrder);
useCoding = true;
constraintLength = 7;
generatorPolynomialOctal = [171 133];
codeRate = 1/2;
viterbiTracebackDepth = 5 * (constraintLength - 1);
trellis = poly2trellis(constraintLength, generatorPolynomialOctal);

pilotSpacing = 4;
pilotIndex = (1:pilotSpacing:Nc).';
dataIndex = setdiff((1:Nc).', pilotIndex, 'stable');
inactiveIndex = setdiff((1:Nc).', [pilotIndex; dataIndex], 'stable');
numPilots = numel(pilotIndex);
numDataSubcarriers = numel(dataIndex);

pilotRandomState = rng;
rng(randomSeed + 1, 'twister');
pilotBits = randi([0 1], numPilots * bitsPerQamSymbol, 1);
pilotValue = qammod(pilotBits, modOrder, ...
    'InputType', 'bit', 'UnitAveragePower', true);
rng(pilotRandomState);

transmitConfig.Nc = Nc;
transmitConfig.pilotIndex = pilotIndex;
transmitConfig.dataIndex = dataIndex;
transmitConfig.pilotValue = pilotValue;
transmitConfig.modOrder = modOrder;
transmitConfig.useCoding = useCoding;
transmitConfig.trellis = trellis;
transmitConfig.codeRate = codeRate;

recoveryConfig = transmitConfig;
recoveryConfig.viterbiTracebackDepth = viterbiTracebackDepth;
% Estimated-channel MMSE uses additive CSI loading. At low SNR the noise
% variance dominates; at high SNR this floor prevents a mismatched Hhat
% from degenerating into an unstable near-ZF inverse.
mmseCsiRegularization = 0.03;
recoveryConfig.mmseCsiRegularization = mmseCsiRegularization;
perfectRecoveryConfig = recoveryConfig;
perfectRecoveryConfig.mmseCsiRegularization = 0;

snrDbList = [0 10 20 30];
numDataTrialsPerSnr = 10;
referenceSnrDb = 20;
sensingCommunicationSnrDb = referenceSnrDb;
sensingSnrDb = 20;

%% 2. Generate one fixed doubly spread communication channel
numCommPaths = 5;
meanDelaySpacingSec = 5e-3;
maxChannelDelaySec = 50e-3;
pathPowerDropDb = 10;
meanLambda = 1.8e-3;
stdLambda = 1.2e-4;
[pathGainTrue, pathDelayTrueSec, lambdaTrue] = ...
    generate_comm_channel_params(numCommPaths, meanDelaySpacingSec, ...
    maxChannelDelaySec, pathPowerDropDb, meanLambda, stdLambda);
lambdaCoarse = mean(lambdaTrue);
residualScaleTrue = (lambdaTrue - lambdaCoarse) / (1 + lambdaCoarse);
residualCfoHzTrue = fc * residualScaleTrue;

Htrue = build_ici_channel_matrix(Nc, pathGainTrue, ...
    pathDelayTrueSec, residualCfoHzTrue, fc, deltaF, fs);
offDiagonalHtrue = Htrue - diag(diag(Htrue));
offDiagonalEnergyRatio = norm(offDiagonalHtrue, 'fro')^2 / ...
    max(norm(Htrue, 'fro')^2, eps);
assert(isequal(size(Htrue), [Nc Nc]));
assert(offDiagonalEnergyRatio > 1e-8, ...
    'The fixed channel must retain nonzero Doppler-induced ICI.');

singularValuesHtrue = svd(Htrue);
conditionNumberHtrue = max(singularValuesHtrue) / ...
    max(min(singularValuesHtrue), realmin);
minimumSingularValueHtrue = min(singularValuesHtrue);

%% 3. Fixed sensing target scene (separate propagation model)
sensingTargetGainTrue = [0.70 + 0.20j; 0.48 - 0.16j; 0.32 + 0.10j];
sensingTargetDelayTrueSec = [6.0e-3; 12.5e-3; 19.0e-3];
sensingTargetDopplerTrueHz = [-0.8; 0.7; 1.6];
numSensingTargets = numel(sensingTargetGainTrue);
assert(max(sensingTargetDelayTrueSec) < Ncp / fs);

%% 4. Build the known pilot vector and the fixed 2D-OMP dictionary
numCodedBitsPerObservation = numDataSubcarriers * bitsPerQamSymbol;
numInformationBitsPerObservation = round( ...
    numCodedBitsPerObservation * codeRate);
deterministicConfig = transmitConfig;
deterministicConfig.informationBits = randi([0 1], ...
    numInformationBitsPerObservation, 1);
deterministicTransmit = build_snapshot_transmit_vectors( ...
    deterministicConfig);
dPilot = deterministicTransmit.dPilot;
dDataDeterministic = deterministicTransmit.dData;

delayOversamplingFactor = 2;
delayGridStepSec = sampleIntervalSec / delayOversamplingFactor;
tauGridSec = (0:delayGridStepSec:maxChannelDelaySec).';
dopplerGridStepHz = 0.1;
dopplerGridHz = (-4:dopplerGridStepHz:4).';
communicationSparsity = numCommPaths;
ompRelativeResidualTolerance = 0;
pilotObservationIndex = (1:Nc).';

communicationDictionary = build_2d_delay_doppler_dictionary( ...
    dPilot, pilotObservationIndex, tauGridSec, dopplerGridHz, ...
    fc, deltaF, fs);
YpilotClean = Htrue * dPilot;
assert(isequal(size(dPilot), [Nc 1]));
assert(isequal(size(YpilotClean), [Nc 1]));

%% 5. Deterministic noiseless Perfect-CSI self-check
YdataNoiseless = Htrue * dDataDeterministic;
noiselessRecovery = recover_snapshot_data(Htrue, YdataNoiseless, ...
    0, perfectRecoveryConfig);
noiselessPreFecBitErrors = sum(noiselessRecovery.detectedCodedBits ~= ...
    deterministicTransmit.codedBits);
noiselessPostFecBitErrors = sum( ...
    noiselessRecovery.decodedInformationBits ~= ...
    deterministicTransmit.informationBits);
noiselessEqualizationRelativeError = norm( ...
    noiselessRecovery.dDataEqualized - dDataDeterministic) / ...
    max(norm(dDataDeterministic), eps);
noiselessReferenceReconstructionVerified = isequal( ...
    noiselessRecovery.dDataHat, dDataDeterministic);
assert(noiselessPreFecBitErrors == 0 && ...
    noiselessPostFecBitErrors == 0 && ...
    noiselessReferenceReconstructionVerified, ...
    'The noiseless Perfect-CSI communication chain must close exactly.');

%% 6. One pilot estimate per SNR, then fixed-Hhat conditional BER trials
numSnrPoints = numel(snrDbList);
estimatedPreFecBitErrors = zeros(numSnrPoints, 1);
estimatedPostFecBitErrors = zeros(numSnrPoints, 1);
perfectPreFecBitErrors = zeros(numSnrPoints, 1);
perfectPostFecBitErrors = zeros(numSnrPoints, 1);
numPreFecBits = zeros(numSnrPoints, 1);
numPostFecBits = zeros(numSnrPoints, 1);
pilotNoiseVariance = zeros(numSnrPoints, 1);
meanDataNoiseVariance = zeros(numSnrPoints, 1);
communicationEstimationRuntimeSec = zeros(numSnrPoints, 1);
pilotReconstructionRelativeError = zeros(numSnrPoints, 1);
channelNmse = zeros(numSnrPoints, 1);
pathDelayRmseSec = zeros(numSnrPoints, 1);
pathDopplerRmseHz = zeros(numSnrPoints, 1);
pathGainNmse = zeros(numSnrPoints, 1);
estimatedPathGainBySnr = complex(zeros(numCommPaths, numSnrPoints));
estimatedPathDelaySecBySnr = zeros(numCommPaths, numSnrPoints);
estimatedPathDopplerHzBySnr = zeros(numCommPaths, numSnrPoints);
supportIndexBySnr = zeros(numCommPaths, numSnrPoints);
estimatedIndexForTruePathBySnr = zeros(numCommPaths, numSnrPoints);

referenceSnrIndex = find(snrDbList == referenceSnrDb, 1);
assert(~isempty(referenceSnrIndex));
HhatReference = [];
representative = struct;
highSnrPerfectErrorDataIndex = zeros(0, 1);
highSnrEstimatedErrorDataIndex = zeros(0, 1);

for snrIndex = 1:numSnrPoints
    snrDb = snrDbList(snrIndex);
    [Ypilot, pilotNoiseVariance(snrIndex)] = ...
        add_awgn_measured(YpilotClean, snrDb);
    estimationTimer = tic;
    [pathGainHat, pathDelayHatSec, pathDopplerHatHz, ...
        supportIndex, ~, estimatedPilotSignal] = ...
        omp_2d_channel_estimation(Ypilot, communicationDictionary, ...
        tauGridSec, dopplerGridHz, communicationSparsity, ...
        ompRelativeResidualTolerance);
    communicationEstimationRuntimeSec(snrIndex) = toc(estimationTimer);
    assert(numel(pathGainHat) == numCommPaths, ...
        'Known-sparsity OMP must return one estimate per fixed path.');

    Hhat = build_ici_channel_matrix(Nc, pathGainHat, ...
        pathDelayHatSec, pathDopplerHatHz, fc, deltaF, fs);
    channelNmse(snrIndex) = norm(Hhat - Htrue, 'fro')^2 / ...
        max(norm(Htrue, 'fro')^2, eps);
    pilotReconstructionRelativeError(snrIndex) = norm( ...
        estimatedPilotSignal - Ypilot) / max(norm(Ypilot), eps);
    [estimatedIndexForTruePath, pathDelayRmseSec(snrIndex), ...
        pathDopplerRmseHz(snrIndex), pathGainNmse(snrIndex)] = ...
        match_estimated_paths(pathGainTrue, pathDelayTrueSec, ...
        residualCfoHzTrue, pathGainHat, pathDelayHatSec, ...
        pathDopplerHatHz, delayGridStepSec, dopplerGridStepHz);

    estimatedPathGainBySnr(:, snrIndex) = pathGainHat;
    estimatedPathDelaySecBySnr(:, snrIndex) = pathDelayHatSec;
    estimatedPathDopplerHzBySnr(:, snrIndex) = pathDopplerHatHz;
    supportIndexBySnr(:, snrIndex) = supportIndex;
    estimatedIndexForTruePathBySnr(:, snrIndex) = ...
        estimatedIndexForTruePath;
    if snrIndex == referenceSnrIndex
        HhatReference = Hhat;
        referenceYpilot = Ypilot;
    end

    dataNoiseVarianceAccumulator = 0;
    for trialIndex = 1:numDataTrialsPerSnr
        trialTransmit = build_snapshot_transmit_vectors(transmitConfig);
        dData = trialTransmit.dData;
        YdataClean = Htrue * dData;
        [Ydata, dataNoiseVariance] = add_awgn_measured( ...
            YdataClean, snrDb);
        dataNoiseVarianceAccumulator = ...
            dataNoiseVarianceAccumulator + dataNoiseVariance;

        estimatedRecovery = recover_snapshot_data(Hhat, Ydata, ...
            dataNoiseVariance, recoveryConfig);
        perfectRecovery = recover_snapshot_data(Htrue, Ydata, ...
            dataNoiseVariance, perfectRecoveryConfig);

        estimatedPreFecBitErrors(snrIndex) = ...
            estimatedPreFecBitErrors(snrIndex) + sum( ...
            estimatedRecovery.detectedCodedBits ~= ...
            trialTransmit.codedBits);
        estimatedPostFecBitErrors(snrIndex) = ...
            estimatedPostFecBitErrors(snrIndex) + sum( ...
            estimatedRecovery.decodedInformationBits ~= ...
            trialTransmit.informationBits);
        perfectPreFecBitErrors(snrIndex) = ...
            perfectPreFecBitErrors(snrIndex) + sum( ...
            perfectRecovery.detectedCodedBits ~= ...
            trialTransmit.codedBits);
        perfectPostFecBitErrors(snrIndex) = ...
            perfectPostFecBitErrors(snrIndex) + sum( ...
            perfectRecovery.decodedInformationBits ~= ...
            trialTransmit.informationBits);
        numPreFecBits(snrIndex) = numPreFecBits(snrIndex) + ...
            trialTransmit.numCodedBits;
        numPostFecBits(snrIndex) = numPostFecBits(snrIndex) + ...
            trialTransmit.numInformationBits;

        if snrDb == sensingCommunicationSnrDb && trialIndex == 1
            representative.dData = dData;
            representative.Ydata = Ydata;
            representative.YdataClean = YdataClean;
            representative.dataNoiseVariance = dataNoiseVariance;
            representative.transmit = trialTransmit;
            representative.estimatedRecovery = estimatedRecovery;
            representative.perfectRecovery = perfectRecovery;
        end

        if snrIndex == numSnrPoints && trialIndex == 1
            perfectBitErrorByCarrier = reshape( ...
                perfectRecovery.detectedCodedBits ~= ...
                trialTransmit.codedBits, bitsPerQamSymbol, []);
            estimatedBitErrorByCarrier = reshape( ...
                estimatedRecovery.detectedCodedBits ~= ...
                trialTransmit.codedBits, bitsPerQamSymbol, []);
            highSnrPerfectErrorDataIndex = dataIndex( ...
                any(perfectBitErrorByCarrier, 1).');
            highSnrEstimatedErrorDataIndex = dataIndex( ...
                any(estimatedBitErrorByCarrier, 1).');
        end
    end
    meanDataNoiseVariance(snrIndex) = ...
        dataNoiseVarianceAccumulator / numDataTrialsPerSnr;
end

estimatedPreFecBer = estimatedPreFecBitErrors ./ numPreFecBits;
estimatedPostFecBer = estimatedPostFecBitErrors ./ numPostFecBits;
perfectPreFecBer = perfectPreFecBitErrors ./ numPreFecBits;
perfectPostFecBer = perfectPostFecBitErrors ./ numPostFecBits;
assert(~isempty(HhatReference));
assert(isfield(representative, 'dData'));

% The dictionary is no longer needed; release it before sensing scans.
clear communicationDictionary;

%% 7. Build one single-pulse sensing echo from the exact communication data
dData = representative.dData;
dDataEqualized = representative.estimatedRecovery.dDataEqualized;
dDataHard = representative.estimatedRecovery.dDataHard;
dDataHat = representative.estimatedRecovery.dDataHat;
dSenseUsed = dData;
assert(isequal(dSenseUsed, dData), ...
    'Sensing illumination must be the exact communication data vector.');

sensingOfdmParams.Nc = Nc;
sensingOfdmParams.Ncp = Ncp;
sensingOfdmParams.fs = fs;
sensingOfdmParams.deltaF = deltaF;
sensingOfdmParams.fc = fc;
sensingOfdmParams.Ts = sampleIntervalSec;
sensingOfdmParams.TsymSec = (Nc + Ncp) / fs;

% This is the only sensing-echo generation call in the default flow.
sensingEcho = generate_multi_target_ofdm_echo(dData, ...
    sensingTargetGainTrue, sensingTargetDelayTrueSec, ...
    sensingTargetDopplerTrueHz, sensingOfdmParams, sensingSnrDb);
Ysense = sensingEcho.yStack;
assert(isequal(size(Ysense), [Nc 1]));

sensingDelayResolutionSec = 1 / (Nc * deltaF);
sensingDopplerResolutionHz = 1 / usefulSymbolDurationSec;
sensingTauGridStepSec = sensingDelayResolutionSec / 2;
sensingDopplerGridStepHz = 0.1;
sensingTauGridSec = (0:sensingTauGridStepSec:24e-3).';
sensingDopplerGridHz = (-3:sensingDopplerGridStepHz:3).';
sensingDelayToleranceSec = 2 * sensingTauGridStepSec;
sensingDopplerToleranceHz = 2 * sensingDopplerGridStepHz;

sensingOptions.atomBlockSize = 16;
sensingOptions.nmsTauBins = 2;
sensingOptions.nmsDopplerBins = 2;
sensingOptions.verbose = false;
sensingOptions.includeIntraSymbolDoppler = true;

perfectMfTimer = tic;
sensingPerfectMatchedFilter = delay_doppler_matched_filter( ...
    Ysense, dData, sensingTauGridSec, sensingDopplerGridHz, ...
    sensingOfdmParams, numSensingTargets, sensingOptions);
perfectMfRuntimeSec = toc(perfectMfTimer);
assistedMfTimer = tic;
sensingAssistedMatchedFilter = delay_doppler_matched_filter( ...
    Ysense, dDataHat, sensingTauGridSec, sensingDopplerGridHz, ...
    sensingOfdmParams, numSensingTargets, sensingOptions);
assistedMfRuntimeSec = toc(assistedMfTimer);

perfectOmpTimer = tic;
sensingPerfectOmp = ici_aware_2d_omp(Ysense, dData, ...
    sensingTauGridSec, sensingDopplerGridHz, sensingOfdmParams, ...
    numSensingTargets, sensingOptions);
perfectOmpRuntimeSec = toc(perfectOmpTimer);
assistedOmpTimer = tic;
sensingAssistedOmp = ici_aware_2d_omp(Ysense, dDataHat, ...
    sensingTauGridSec, sensingDopplerGridHz, sensingOfdmParams, ...
    numSensingTargets, sensingOptions);
assistedOmpRuntimeSec = toc(assistedOmpTimer);

sensingPerfectMfEvaluation = evaluate_multi_target_sensing( ...
    sensingTargetGainTrue, sensingTargetDelayTrueSec, ...
    sensingTargetDopplerTrueHz, sensingPerfectMatchedFilter, ...
    sensingEcho.yCleanStack, sensingDelayResolutionSec, ...
    sensingDopplerResolutionHz, sensingDelayToleranceSec, ...
    sensingDopplerToleranceHz);
sensingAssistedMfEvaluation = evaluate_multi_target_sensing( ...
    sensingTargetGainTrue, sensingTargetDelayTrueSec, ...
    sensingTargetDopplerTrueHz, sensingAssistedMatchedFilter, ...
    sensingEcho.yCleanStack, sensingDelayResolutionSec, ...
    sensingDopplerResolutionHz, sensingDelayToleranceSec, ...
    sensingDopplerToleranceHz);
sensingPerfectOmpEvaluation = evaluate_multi_target_sensing( ...
    sensingTargetGainTrue, sensingTargetDelayTrueSec, ...
    sensingTargetDopplerTrueHz, sensingPerfectOmp, ...
    sensingEcho.yCleanStack, sensingDelayResolutionSec, ...
    sensingDopplerResolutionHz, sensingDelayToleranceSec, ...
    sensingDopplerToleranceHz);
sensingAssistedOmpEvaluation = evaluate_multi_target_sensing( ...
    sensingTargetGainTrue, sensingTargetDelayTrueSec, ...
    sensingTargetDopplerTrueHz, sensingAssistedOmp, ...
    sensingEcho.yCleanStack, sensingDelayResolutionSec, ...
    sensingDopplerResolutionHz, sensingDelayToleranceSec, ...
    sensingDopplerToleranceHz);

communicationReferenceSymbolErrorRate = mean( ...
    abs(dDataHat(dataIndex) - dData(dataIndex)) > 1e-12);
sharedWaveformVerified = isequal(dSenseUsed, dData);
communicationObservationWaveformVerified = norm( ...
    representative.YdataClean - Htrue * dSenseUsed) / ...
    max(norm(representative.YdataClean), eps) < 1e-12;
sameSensingEchoVerified = isequal(Ysense, sensingEcho.yStack);
assert(sharedWaveformVerified && communicationObservationWaveformVerified && ...
    sameSensingEchoVerified);

%% 8. Dimension and invariant checks
Hhat = HhatReference;
Ypilot = referenceYpilot;
Ydata = representative.Ydata;
assert(isequal(size(dPilot), [Nc 1]));
assert(isequal(size(Ypilot), [Nc 1]));
assert(isequal(size(Htrue), [Nc Nc]));
assert(isequal(size(Hhat), [Nc Nc]));
assert(isequal(size(dData), [Nc 1]));
assert(isequal(size(Ydata), [Nc 1]));
assert(isequal(size(dDataEqualized), [Nc 1]));
assert(isequal(size(dDataHard), [Nc 1]));
assert(isequal(size(dDataHat), [Nc 1]));
assert(isequal(size(Ysense), [Nc 1]));
assert(isempty(inactiveIndex), ...
    'The current mapping expects pilot and data carriers to cover Nc.');

dimensions.dPilot = size(dPilot);
dimensions.Ypilot = size(Ypilot);
dimensions.Htrue = size(Htrue);
dimensions.Hhat = size(Hhat);
dimensions.dData = size(dData);
dimensions.Ydata = size(Ydata);
dimensions.dDataEqualized = size(dDataEqualized);
dimensions.dDataHard = size(dDataHard);
dimensions.dDataHat = size(dDataHat);
dimensions.Ysense = size(Ysense);
dimensions.perfectSensingReference = size(dData);
dimensions.assistedSensingReference = size(dDataHat);

%% 9. Save numerical results and figures
snapshotResults.status = 'numerics_complete';
snapshotResults.performanceLabel = performanceLabel;
snapshotResults.configuration.simulationMode = simulationMode;
snapshotResults.configuration.randomSeed = randomSeed;
snapshotResults.configuration.Nc = Nc;
snapshotResults.configuration.Ncp = Ncp;
snapshotResults.configuration.fc = fc;
snapshotResults.configuration.fs = fs;
snapshotResults.configuration.deltaF = deltaF;
snapshotResults.configuration.modOrder = modOrder;
snapshotResults.configuration.useCoding = useCoding;
snapshotResults.configuration.codeRate = codeRate;
snapshotResults.configuration.constraintLength = constraintLength;
snapshotResults.configuration.generatorPolynomialOctal = ...
    generatorPolynomialOctal;
snapshotResults.configuration.viterbiTracebackDepth = ...
    viterbiTracebackDepth;
snapshotResults.configuration.pilotSpacing = pilotSpacing;
snapshotResults.configuration.pilotIndex = pilotIndex;
snapshotResults.configuration.dataIndex = dataIndex;
snapshotResults.configuration.inactiveIndex = inactiveIndex;
snapshotResults.configuration.snrDbList = snrDbList;
snapshotResults.configuration.numDataTrialsPerSnr = ...
    numDataTrialsPerSnr;
snapshotResults.configuration.sensingSnrDb = sensingSnrDb;
snapshotResults.configuration.sensingCommunicationSnrDb = ...
    sensingCommunicationSnrDb;
snapshotResults.configuration.channelEstimateReuse = ...
    'one independent noisy Ypilot and one 2D-OMP run per SNR';
snapshotResults.configuration.pilotDataNoiseIndependent = true;
snapshotResults.configuration.estimatedCsiRegularization = ...
    mmseCsiRegularization;
snapshotResults.configuration.perfectCsiRegularization = 0;
snapshotResults.configuration.equalizer = ...
    'full-matrix robust MMSE with additive CSI loading';
snapshotResults.configuration.communicationTauGridSec = tauGridSec;
snapshotResults.configuration.communicationDopplerGridHz = ...
    dopplerGridHz;
snapshotResults.configuration.communicationSparsity = ...
    communicationSparsity;
snapshotResults.configuration.ompRelativeResidualTolerance = ...
    ompRelativeResidualTolerance;
snapshotResults.configuration.matlabVersion = version;
snapshotResults.configuration.toolboxVersions = ver;
snapshotResults.dimensions = dimensions;

snapshotResults.communication.truePathGain = pathGainTrue;
snapshotResults.communication.truePathDelaySec = pathDelayTrueSec;
snapshotResults.communication.trueLambda = lambdaTrue;
snapshotResults.communication.lambdaCoarse = lambdaCoarse;
snapshotResults.communication.trueResidualCfoHz = residualCfoHzTrue;
snapshotResults.communication.Htrue = Htrue;
snapshotResults.communication.HhatReference = HhatReference;
snapshotResults.communication.referenceSnrDb = referenceSnrDb;
snapshotResults.communication.offDiagonalEnergyRatio = ...
    offDiagonalEnergyRatio;
snapshotResults.communication.conditionNumberHtrue = conditionNumberHtrue;
snapshotResults.communication.minimumSingularValueHtrue = ...
    minimumSingularValueHtrue;
snapshotResults.communication.singularValuesHtrue = singularValuesHtrue;
snapshotResults.communication.noiselessPreFecBitErrors = ...
    noiselessPreFecBitErrors;
snapshotResults.communication.noiselessPostFecBitErrors = ...
    noiselessPostFecBitErrors;
snapshotResults.communication.noiselessEqualizationRelativeError = ...
    noiselessEqualizationRelativeError;
snapshotResults.communication.noiselessReferenceReconstructionVerified = ...
    noiselessReferenceReconstructionVerified;
snapshotResults.communication.estimatedPreFecBer = estimatedPreFecBer;
snapshotResults.communication.estimatedPostFecBer = estimatedPostFecBer;
snapshotResults.communication.perfectPreFecBer = perfectPreFecBer;
snapshotResults.communication.perfectPostFecBer = perfectPostFecBer;
snapshotResults.communication.estimatedPreFecBitErrors = ...
    estimatedPreFecBitErrors;
snapshotResults.communication.estimatedPostFecBitErrors = ...
    estimatedPostFecBitErrors;
snapshotResults.communication.perfectPreFecBitErrors = ...
    perfectPreFecBitErrors;
snapshotResults.communication.perfectPostFecBitErrors = ...
    perfectPostFecBitErrors;
snapshotResults.communication.numPreFecBits = numPreFecBits;
snapshotResults.communication.numPostFecBits = numPostFecBits;
snapshotResults.communication.pilotNoiseVariance = pilotNoiseVariance;
snapshotResults.communication.meanDataNoiseVariance = ...
    meanDataNoiseVariance;
snapshotResults.communication.meanEffectiveMmseRegularization = ...
    meanDataNoiseVariance + mmseCsiRegularization;
snapshotResults.communication.channelNmse = channelNmse;
snapshotResults.communication.pilotReconstructionRelativeError = ...
    pilotReconstructionRelativeError;
snapshotResults.communication.pathDelayRmseSec = pathDelayRmseSec;
snapshotResults.communication.pathDopplerRmseHz = pathDopplerRmseHz;
snapshotResults.communication.pathGainNmse = pathGainNmse;
snapshotResults.communication.estimatedPathGainBySnr = ...
    estimatedPathGainBySnr;
snapshotResults.communication.estimatedPathDelaySecBySnr = ...
    estimatedPathDelaySecBySnr;
snapshotResults.communication.estimatedPathDopplerHzBySnr = ...
    estimatedPathDopplerHzBySnr;
snapshotResults.communication.supportIndexBySnr = supportIndexBySnr;
snapshotResults.communication.estimatedIndexForTruePathBySnr = ...
    estimatedIndexForTruePathBySnr;
snapshotResults.communication.estimationRuntimeSec = ...
    communicationEstimationRuntimeSec;
snapshotResults.communication.highSnrPerfectErrorDataIndex = ...
    highSnrPerfectErrorDataIndex;
snapshotResults.communication.highSnrEstimatedErrorDataIndex = ...
    highSnrEstimatedErrorDataIndex;
snapshotResults.communication.representative.dPilot = dPilot;
snapshotResults.communication.representative.Ypilot = Ypilot;
snapshotResults.communication.representative.dData = dData;
snapshotResults.communication.representative.Ydata = Ydata;
snapshotResults.communication.representative.dDataEqualized = ...
    dDataEqualized;
snapshotResults.communication.representative.dDataHard = dDataHard;
snapshotResults.communication.representative.dDataHat = dDataHat;
snapshotResults.communication.representative.referenceConstruction = ...
    representative.estimatedRecovery.referenceConstruction;

snapshotResults.sensing.trueTargetGain = sensingTargetGainTrue;
snapshotResults.sensing.trueTargetDelaySec = sensingTargetDelayTrueSec;
snapshotResults.sensing.trueTargetDopplerHz = sensingTargetDopplerTrueHz;
snapshotResults.sensing.Ysense = Ysense;
snapshotResults.sensing.yClean = sensingEcho.yCleanStack;
snapshotResults.sensing.noiseVariance = sensingEcho.noiseVariance;
snapshotResults.sensing.perfectReference = dData;
snapshotResults.sensing.communicationAssistedReference = dDataHat;
snapshotResults.sensing.sharedWaveformVerified = sharedWaveformVerified;
snapshotResults.sensing.communicationObservationWaveformVerified = ...
    communicationObservationWaveformVerified;
snapshotResults.sensing.sameEchoVerified = sameSensingEchoVerified;
snapshotResults.sensing.echoGenerationCount = 1;
snapshotResults.sensing.communicationReferenceSymbolErrorRate = ...
    communicationReferenceSymbolErrorRate;
snapshotResults.sensing.delayResolutionSec = ...
    sensingDelayResolutionSec;
snapshotResults.sensing.dopplerResolutionHz = ...
    sensingDopplerResolutionHz;
snapshotResults.sensing.delayGridStepSec = sensingTauGridStepSec;
snapshotResults.sensing.dopplerGridStepHz = ...
    sensingDopplerGridStepHz;
snapshotResults.sensing.tauGridSec = sensingTauGridSec;
snapshotResults.sensing.dopplerGridHz = sensingDopplerGridHz;
snapshotResults.sensing.perfectMatchedFilter = ...
    sensingPerfectMatchedFilter;
snapshotResults.sensing.assistedMatchedFilter = ...
    sensingAssistedMatchedFilter;
snapshotResults.sensing.perfectOmp = sensingPerfectOmp;
snapshotResults.sensing.assistedOmp = sensingAssistedOmp;
snapshotResults.sensing.perfectMfEvaluation = ...
    sensingPerfectMfEvaluation;
snapshotResults.sensing.assistedMfEvaluation = ...
    sensingAssistedMfEvaluation;
snapshotResults.sensing.perfectOmpEvaluation = ...
    sensingPerfectOmpEvaluation;
snapshotResults.sensing.assistedOmpEvaluation = ...
    sensingAssistedOmpEvaluation;
snapshotResults.sensing.runtimeSec = struct( ...
    'perfectMatchedFilter', perfectMfRuntimeSec, ...
    'assistedMatchedFilter', assistedMfRuntimeSec, ...
    'perfectOmp', perfectOmpRuntimeSec, ...
    'assistedOmp', assistedOmpRuntimeSec);

matPath = fullfile(resultsDir, 'algorithm_snapshot_results.mat');
save(matPath, 'snapshotResults', '-v7.3');

berTable = table(snrDbList(:), estimatedPreFecBer, ...
    estimatedPostFecBer, perfectPreFecBer, perfectPostFecBer, ...
    channelNmse, pathDelayRmseSec * 1e3, pathDopplerRmseHz, ...
    pilotNoiseVariance, meanDataNoiseVariance, ...
    meanDataNoiseVariance + mmseCsiRegularization, numPostFecBits, ...
    'VariableNames', {'SNR_dB', 'EstimatedPreFecBER', ...
    'EstimatedPostFecBER', 'PerfectPreFecBER', ...
    'PerfectPostFecBER', 'H_NMSE', 'DelayRMSE_ms', ...
    'DopplerRMSE_Hz', 'PilotNoiseVariance', ...
    'MeanDataNoiseVariance', 'MeanEffectiveMMSERegularization', ...
    'InformationBits'});
csvPath = fullfile(resultsDir, 'algorithm_snapshot_ber.csv');
writetable(berTable, csvPath);

figureHandle = figure('Visible', 'on', 'Color', 'w', ...
    'Position', [40 40 1500 850]);
tiledlayout(2, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
matchedReferenceIndex = estimatedIndexForTruePathBySnr(:, ...
    referenceSnrIndex);
scatter(residualCfoHzTrue, ...
    pathDelayTrueSec * 1e3, 65, 'k', 'o', 'filled');
hold on;
scatter(estimatedPathDopplerHzBySnr(matchedReferenceIndex, ...
    referenceSnrIndex), estimatedPathDelaySecBySnr( ...
    matchedReferenceIndex, referenceSnrIndex) * 1e3, 70, 'r', 'x', ...
    'LineWidth', 1.7);
grid on;
xlabel('Residual Doppler (Hz)');
ylabel('Delay (ms)');
legend('True', '2D-OMP', 'Location', 'best');
title(sprintf('Path estimates at %g dB', referenceSnrDb));

nexttile;
imagesc(abs(Htrue));
axis image;
colorbar;
channelMagnitudeLimit = max([abs(Htrue(:)); abs(HhatReference(:))]);
clim([0 channelMagnitudeLimit]);
xlabel('Input carrier');
ylabel('Output carrier');
title(sprintf('|Htrue|, off-diagonal %.3g', ...
    offDiagonalEnergyRatio));

nexttile;
imagesc(abs(HhatReference));
axis image;
colorbar;
clim([0 channelMagnitudeLimit]);
xlabel('Input carrier');
ylabel('Output carrier');
title(sprintf('|Hhat|, NMSE %.3g', channelNmse(referenceSnrIndex)));

nexttile;
preFecPlotFloor = 0.5 ./ numPreFecBits;
postFecPlotFloor = 0.5 ./ numPostFecBits;
semilogy(snrDbList, max(estimatedPreFecBer, preFecPlotFloor), ...
    '-o', 'LineWidth', 1.5);
hold on;
semilogy(snrDbList, max(estimatedPostFecBer, postFecPlotFloor), ...
    '-s', 'LineWidth', 1.5);
semilogy(snrDbList, max(perfectPreFecBer, preFecPlotFloor), ...
    '--o', 'LineWidth', 1.3);
semilogy(snrDbList, max(perfectPostFecBer, postFecPlotFloor), ...
    '--s', 'LineWidth', 1.3);
grid on;
xlabel('SNR (dB)');
ylabel('BER');
legend('2D-OMP robust-MMSE pre-FEC', ...
    '2D-OMP robust-MMSE post-FEC', ...
    'Perfect CSI pre-FEC', 'Perfect CSI post-FEC', ...
    'Location', 'southwest');
title('Fixed-channel robust-MMSE BER (zero events shown at 0.5/N)');

nexttile;
perfectMapDb = 10 * log10(sensingPerfectMatchedFilter.matchMap / ...
    max(sensingPerfectMatchedFilter.matchMap(:)) + eps);
imagesc(sensingDopplerGridHz, sensingTauGridSec * 1e3, perfectMapDb);
axis xy;
colorbar;
clim([-35 0]);
hold on;
plot(sensingTargetDopplerTrueHz, sensingTargetDelayTrueSec * 1e3, ...
    'wo', 'LineWidth', 1.4);
plot(sensingPerfectOmp.estimatedDoppler, ...
    sensingPerfectOmp.estimatedDelay * 1e3, 'rx', 'LineWidth', 1.4);
xlabel('Doppler (Hz)');
ylabel('Delay (ms)');
title('Perfect transmit reference');

nexttile;
assistedMapDb = 10 * log10(sensingAssistedMatchedFilter.matchMap / ...
    max(sensingAssistedMatchedFilter.matchMap(:)) + eps);
imagesc(sensingDopplerGridHz, sensingTauGridSec * 1e3, assistedMapDb);
axis xy;
colorbar;
clim([-35 0]);
hold on;
plot(sensingTargetDopplerTrueHz, sensingTargetDelayTrueSec * 1e3, ...
    'wo', 'LineWidth', 1.4);
plot(sensingAssistedOmp.estimatedDoppler, ...
    sensingAssistedOmp.estimatedDelay * 1e3, 'rx', 'LineWidth', 1.4);
xlabel('Doppler (Hz)');
ylabel('Delay (ms)');
title(sprintf('Communication-assisted, SER %.3g', ...
    communicationReferenceSymbolErrorRate));

pngPath = fullfile(resultsDir, 'algorithm_snapshot_diagnostics.png');
figPath = fullfile(resultsDir, 'algorithm_snapshot_diagnostics.fig');
print(figureHandle, pngPath, '-dpng', '-r180');
savefig(figureHandle, figPath);
drawnow;

% Mark the run successful only after every requested result artifact exists.
snapshotResults.status = 'success';
save(matPath, 'snapshotResults', '-v7.3');

%% 10. Console summary
fprintf('\nALGORITHM_SNAPSHOT_RUN_PASS=1\n');
fprintf('Mode: %s (%s)\n', simulationMode, performanceLabel);
fprintf('Dimensions dPilot/Ypilot/Htrue/Hhat/dData/Ydata/Ysense: ');
fprintf('%dx%d, %dx%d, %dx%d, %dx%d, %dx%d, %dx%d, %dx%d\n', ...
    size(dPilot), size(Ypilot), size(Htrue), size(Hhat), ...
    size(dData), size(Ydata), size(Ysense));
fprintf('Htrue off-diagonal energy ratio: %.6g\n', ...
    offDiagonalEnergyRatio);
fprintf('Noiseless Perfect CSI pre/post errors: %d / %d\n', ...
    noiselessPreFecBitErrors, noiselessPostFecBitErrors);
fprintf('Reference-SNR H-NMSE at %g dB: %.6g\n', ...
    referenceSnrDb, channelNmse(referenceSnrIndex));
fprintf('Estimated-CSI MMSE regularization floor: %.6g\n', ...
    mmseCsiRegularization);
fprintf('Estimated post-FEC BER by SNR:');
fprintf(' %.6g', estimatedPostFecBer);
fprintf('\nPerfect post-FEC BER by SNR:');
fprintf(' %.6g', perfectPostFecBer);
fprintf('\nShared waveform verified: %d; same Ysense verified: %d\n', ...
    sharedWaveformVerified, sameSensingEchoVerified);
fprintf(['Sensing Perfect OMP delay/Doppler RMSE: %.6g ms / ' ...
    '%.6g Hz, echo NMSE %.6g, correct %d/%d\n'], ...
    sensingPerfectOmpEvaluation.delayRMSESec * 1e3, ...
    sensingPerfectOmpEvaluation.dopplerRMSEHz, ...
    sensingPerfectOmpEvaluation.echoNMSE, ...
    sensingPerfectOmpEvaluation.numTargetsDetectedCorrectly, ...
    numSensingTargets);
fprintf(['Sensing Assisted OMP delay/Doppler RMSE: %.6g ms / ' ...
    '%.6g Hz, echo NMSE %.6g, correct %d/%d\n'], ...
    sensingAssistedOmpEvaluation.delayRMSESec * 1e3, ...
    sensingAssistedOmpEvaluation.dopplerRMSEHz, ...
    sensingAssistedOmpEvaluation.echoNMSE, ...
    sensingAssistedOmpEvaluation.numTargetsDetectedCorrectly, ...
    numSensingTargets);
fprintf('Saved results: %s\n', matPath);
fprintf('Saved BER table: %s\n', csvPath);
fprintf('Saved diagnostics: %s\n', pngPath);
