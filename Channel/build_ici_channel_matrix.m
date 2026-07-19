function H = build_ici_channel_matrix(numSubcarriers, pathGain, ...
    pathDelaySec, residualCfoHz, carrierFrequencyHz, ...
    subcarrierSpacingHz, sampleRateHz)
%BUILD_ICI_CHANNEL_MATRIX 构造完整频域 ICI 信道矩阵。
%
% 输入：
%   numSubcarriers         - 标量，Nc
%   pathGain               - [P,1]，复路径增益 A_p
%   pathDelaySec           - [P,1]，路径时延 tau_p，单位 s
%   residualCfoHz          - [P,1]，残余 CFO nu_p，单位 Hz
%   carrierFrequencyHz     - 标量，载频 f_c，单位 Hz
%   subcarrierSpacingHz    - 标量，Delta f，单位 Hz
%   sampleRateHz           - 标量，采样率 f_s，单位 Hz
%
% 输出：
%   H - [Nc,Nc]，完整频域矩阵；对角项为有效子载波信道，非对角项为 ICI
%
% 论文对应：式(12)、式(25)。矩阵定义为
%   H = sum_p A'_p * F * D(nu_p) * F^H * B(tau_p)。
% F 为单位化 DFT。实现中将单位阵视为 Nc 个频域基向量，沿矩阵第一维
% 批量执行单位化 IFFT/FFT；这与逐列生成完全等价，但避免稠密 DFT 乘法。

    pathGain = pathGain(:);
    pathDelaySec = pathDelaySec(:);
    residualCfoHz = residualCfoHz(:);
    numPaths = numel(pathGain);
    if numel(pathDelaySec) ~= numPaths || numel(residualCfoHz) ~= numPaths
        error('build_ici_channel_matrix:PathSizeMismatch', ...
            'pathGain、pathDelaySec 和 residualCfoHz 必须具有相同长度。');
    end

    subcarrierIndex = (0:numSubcarriers - 1).';
    sampleIndex = (0:numSubcarriers - 1).';
    frequencyBasis = eye(numSubcarriers);
    H = complex(zeros(numSubcarriers, numSubcarriers));

    for pathIndex = 1:numPaths
        delayPhase = exp(-1j * 2 * pi * subcarrierIndex * ...
            subcarrierSpacingHz * pathDelaySec(pathIndex));
        dopplerPhase = exp(1j * 2 * pi * residualCfoHz(pathIndex) * ...
            sampleIndex / sampleRateHz);
        effectiveGain = pathGain(pathIndex) * exp(-1j * 2 * pi * ...
            carrierFrequencyHz * pathDelaySec(pathIndex));

        delayedTimeBasis = ifft(delayPhase .* frequencyBasis, ...
            numSubcarriers, 1) * sqrt(numSubcarriers);
        dopplerTimeBasis = dopplerPhase .* delayedTimeBasis;
        pathFrequencyMatrix = fft(dopplerTimeBasis, ...
            numSubcarriers, 1) / sqrt(numSubcarriers);
        H = H + effectiveGain * pathFrequencyMatrix;
    end
end
