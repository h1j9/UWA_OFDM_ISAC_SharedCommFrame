function validation = test_algorithm_snapshot_invariants()
%TEST_ALGORITHM_SNAPSHOT_INVARIANTS Focused single-snapshot regression.

    testFile = mfilename('fullpath');
    projectRoot = fileparts(fileparts(testFile));
    addpath(projectRoot);
    addpath(fullfile(projectRoot, 'Channel'));
    addpath(fullfile(projectRoot, 'ChannelEstimation'));
    addpath(fullfile(projectRoot, 'Communication'));
    addpath(fullfile(projectRoot, 'Equalization'));
    addpath(fullfile(projectRoot, 'Sensing'));

    rng(71, 'twister');
    Nc = 64;
    Ncp = 16;
    fs = 1e3;
    fc = 4e3;
    deltaF = fs / Nc;
    pilotIndex = (1:4:Nc).';
    dataIndex = setdiff((1:Nc).', pilotIndex, 'stable');
    pilotValue = ones(numel(pilotIndex), 1);

    config.Nc = Nc;
    config.pilotIndex = pilotIndex;
    config.dataIndex = dataIndex;
    config.pilotValue = pilotValue;
    config.modOrder = 4;
    config.useCoding = false;
    transmit = build_snapshot_transmit_vectors(config);

    pathGainTrue = [0.8 + 0.1j; 0.35 - 0.2j];
    pathDelayTrueSec = [0; 2e-3];
    pathDopplerTrueHz = [-0.5; 0.5];
    Htrue = build_ici_channel_matrix(Nc, pathGainTrue, ...
        pathDelayTrueSec, pathDopplerTrueHz, fc, deltaF, fs);
    offDiagonal = Htrue - diag(diag(Htrue));
    offDiagonalEnergyRatio = norm(offDiagonal, 'fro')^2 / ...
        norm(Htrue, 'fro')^2;
    assert(offDiagonalEnergyRatio > 1e-8);

    Ypilot = Htrue * transmit.dPilot;
    tauGridSec = (0:1e-3:4e-3).';
    dopplerGridHz = (-1:0.5:1).';
    observationIndex = (1:Nc).';
    dictionary = build_2d_delay_doppler_dictionary( ...
        transmit.dPilot, observationIndex, tauGridSec, ...
        dopplerGridHz, fc, deltaF, fs);
    [gainHat, tauHat, dopplerHat] = omp_2d_channel_estimation( ...
        Ypilot, dictionary, tauGridSec, dopplerGridHz, 2, 0);
    Hhat = build_ici_channel_matrix(Nc, gainHat, tauHat, ...
        dopplerHat, fc, deltaF, fs);
    channelNmse = norm(Hhat - Htrue, 'fro')^2 / norm(Htrue, 'fro')^2;
    assert(channelNmse < 1e-12, ...
        'On-grid noiseless 2D-OMP must reconstruct the snapshot channel.');

    Ydata = Htrue * transmit.dData;
    recovery = recover_snapshot_data(Hhat, Ydata, 0, config);
    assert(isequal(recovery.detectedCodedBits, transmit.codedBits));
    assert(isequal(recovery.decodedInformationBits, ...
        transmit.informationBits));
    assert(isequal(recovery.dDataHard, transmit.dData));
    assert(isequal(recovery.dDataHat, transmit.dData));
    assert(recovery.mmseCsiRegularization == 0);
    assert(recovery.effectiveMmseRegularization == 0);

    robustConfig = config;
    robustConfig.mmseCsiRegularization = 0.03;
    robustRecovery = recover_snapshot_data(Hhat, Ydata, 0, robustConfig);
    assert(robustRecovery.mmseCsiRegularization == 0.03);
    assert(robustRecovery.effectiveMmseRegularization == 0.03);
    assert(isequal(size(robustRecovery.dDataEqualized), [Nc 1]));

    codedConfig = config;
    codedConfig.useCoding = true;
    codedConfig.trellis = poly2trellis(7, [171 133]);
    codedConfig.codeRate = 1/2;
    codedConfig.viterbiTracebackDepth = 30;
    codedTransmit = build_snapshot_transmit_vectors(codedConfig);
    codedYdata = Htrue * codedTransmit.dData;
    codedRecovery = recover_snapshot_data(Hhat, codedYdata, 0, ...
        codedConfig);
    assert(isequal(codedRecovery.decodedInformationBits, ...
        codedTransmit.informationBits));
    assert(isequal(codedRecovery.reconstructedCodedBits, ...
        codedTransmit.codedBits));
    assert(isequal(codedRecovery.dDataHat, codedTransmit.dData), ...
        'Decoded/re-encoded/remodulated reference must close exactly.');

    sensingParams.Nc = Nc;
    sensingParams.Ncp = Ncp;
    sensingParams.fs = fs;
    sensingParams.deltaF = deltaF;
    sensingParams.fc = fc;
    sensingParams.Ts = 1 / fs;
    sensingParams.TsymSec = (Nc + Ncp) / fs;
    targetGain = 0.6 - 0.15j;
    targetDelaySec = 2e-3;
    targetDopplerHz = 0.5;
    sensingEcho = generate_multi_target_ofdm_echo(transmit.dData, ...
        targetGain, targetDelaySec, targetDopplerHz, sensingParams, Inf);
    assert(isequal(size(sensingEcho.yStack), [Nc 1]));

    sensingOptions.atomBlockSize = 4;
    sensingOptions.nmsTauBins = 1;
    sensingOptions.nmsDopplerBins = 1;
    sensingOptions.verbose = false;
    perfectResult = ici_aware_2d_omp(sensingEcho.yStack, ...
        transmit.dData, tauGridSec, dopplerGridHz, sensingParams, ...
        1, sensingOptions);
    assistedResult = ici_aware_2d_omp(sensingEcho.yStack, ...
        recovery.dDataHat, tauGridSec, dopplerGridHz, sensingParams, ...
        1, sensingOptions);
    assert(abs(perfectResult.estimatedDelay - targetDelaySec) < 1e-12);
    assert(abs(perfectResult.estimatedDoppler - targetDopplerHz) < 1e-12);
    assert(norm(perfectResult.yReconstructed - ...
        sensingEcho.yCleanStack) / norm(sensingEcho.yCleanStack) < 1e-8);
    assert(isequal(perfectResult.estimatedDelay, ...
        assistedResult.estimatedDelay));
    assert(isequal(perfectResult.estimatedDoppler, ...
        assistedResult.estimatedDoppler));

    validation.pass = true;
    validation.Nc = Nc;
    validation.channelNmse = channelNmse;
    validation.codedReferenceVerified = isequal( ...
        codedRecovery.dDataHat, codedTransmit.dData);
    validation.offDiagonalEnergyRatio = offDiagonalEnergyRatio;
    validation.sensingRelativeResidual = norm( ...
        perfectResult.yReconstructed - sensingEcho.yCleanStack) / ...
        norm(sensingEcho.yCleanStack);
end
