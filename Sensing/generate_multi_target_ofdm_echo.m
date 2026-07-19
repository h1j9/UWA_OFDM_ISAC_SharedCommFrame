function echoResult = generate_multi_target_ofdm_echo(dSense, ...
    targetGain, targetDelaySec, targetDopplerHz, ofdmParams, snrDb)
%GENERATE_MULTI_TARGET_OFDM_ECHO 生成多符号、多目标 OFDM 联合回波。
%
% 所有目标干净回波先相干叠加，然后只统一加入一次复 AWGN。snrDb=Inf
% 表示严格无噪声。当前模型不叠加通信直达多径，也不引入数据恢复误差。

    targetGain = targetGain(:);
    targetDelaySec = targetDelaySec(:);
    targetDopplerHz = targetDopplerHz(:);
    numTargets = numel(targetGain);
    if numTargets < 1 || numel(targetDelaySec) ~= numTargets || ...
            numel(targetDopplerHz) ~= numTargets
        error('generate_multi_target_ofdm_echo:TargetSizeMismatch', ...
            '目标增益、时延和 Doppler 必须为长度相同的非空向量。');
    end

    Nc = ofdmParams.Nc;
    numSensingSymbols = size(dSense, 2);
    assert(size(dSense, 1) == Nc, 'dSense 第一维必须等于 Nc。');
    assert(max(targetDelaySec) < ofdmParams.Ncp / ofdmParams.fs, ...
        '所有目标时延必须严格位于 CP 覆盖范围内。');

    yCleanStack = complex(zeros(Nc * numSensingSymbols, 1));
    for targetIndex = 1:numTargets
        targetAtom = build_ici_aware_target_atom(dSense, ...
            targetDelaySec(targetIndex), targetDopplerHz(targetIndex), ...
            ofdmParams);
        yCleanStack = yCleanStack + targetGain(targetIndex) * targetAtom;
    end

    ySenseCleanTime = reshape(yCleanStack, Nc, numSensingSymbols);
    if isinf(snrDb) && snrDb > 0
        noiseVariance = 0;
        noise = complex(zeros(size(ySenseCleanTime)));
    else
        validateattributes(snrDb, {'numeric'}, ...
            {'scalar', 'real', 'finite'});
        signalPower = mean(abs(ySenseCleanTime(:)).^2);
        noiseVariance = signalPower / 10^(snrDb / 10);
        noise = sqrt(noiseVariance / 2) * ...
            (randn(size(ySenseCleanTime)) + ...
            1j * randn(size(ySenseCleanTime)));
    end
    ySenseTime = ySenseCleanTime + noise;
    YSenseFreq = fft(ySenseTime, Nc, 1) / sqrt(Nc);

    assert(isequal(size(ySenseTime), [Nc numSensingSymbols]), ...
        'ySenseTime 维度错误。');
    assert(isequal(size(ySenseCleanTime), [Nc numSensingSymbols]), ...
        'ySenseCleanTime 维度错误。');
    assert(isequal(size(YSenseFreq), [Nc numSensingSymbols]), ...
        'YSenseFreq 维度错误。');

    echoResult.ySenseTime = ySenseTime;
    echoResult.ySenseCleanTime = ySenseCleanTime;
    echoResult.YSenseFreq = YSenseFreq;
    echoResult.yStack = ySenseTime(:);
    echoResult.yCleanStack = yCleanStack;
    echoResult.noiseVariance = noiseVariance;
end
