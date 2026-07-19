function atom = build_ici_aware_target_atom( ...
    dSense, tauSec, dopplerHz, ofdmParams)
%BUILD_ICI_AWARE_TARGET_ATOM 构造多符号 OFDM 目标的完整 ICI-aware 原子。
%
% 对第 m 个 OFDM 符号，原子为
%   exp(-j*2*pi*fc*tau) * D_m(nu) * F^H * B(tau) * dSense(:,m)，
% 其中 D_m(nu) 使用绝对时间 m*Tsym+n*Ts，因此 Doppler 相位不会在
% OFDM 符号边界处重置。输出按 MATLAB 列优先顺序堆叠为 Nc*M x 1。
% 原子不包含目标复增益，后续 LS 系数直接对应物理反射系数。

    requiredFields = {'Nc', 'deltaF', 'fc', 'Ts', 'TsymSec'};
    for fieldIndex = 1:numel(requiredFields)
        if ~isfield(ofdmParams, requiredFields{fieldIndex})
            error('build_ici_aware_target_atom:MissingParameter', ...
                'ofdmParams 缺少字段 %s。', requiredFields{fieldIndex});
        end
    end

    validateattributes(tauSec, {'numeric'}, ...
        {'scalar', 'real', 'finite', 'nonnegative'});
    validateattributes(dopplerHz, {'numeric'}, ...
        {'scalar', 'real', 'finite'});

    Nc = ofdmParams.Nc;
    [numSubcarriers, numSensingSymbols] = size(dSense);
    if numSubcarriers ~= Nc
        error('build_ici_aware_target_atom:DimensionMismatch', ...
            'dSense 第一维必须等于 Nc。');
    end
    subcarrierIndex = (0:Nc - 1).';
    sampleIndex = (0:Nc - 1).';
    symbolIndex = 0:numSensingSymbols - 1;
    absoluteTimeSec = sampleIndex * ofdmParams.Ts + ...
        symbolIndex * ofdmParams.TsymSec;

    delayPhase = exp(-1j * 2 * pi * subcarrierIndex * ...
        ofdmParams.deltaF * tauSec);
    delayedTimeSymbols = ifft(delayPhase .* dSense, Nc, 1) * sqrt(Nc);
    dopplerPhase = exp(1j * 2 * pi * dopplerHz * absoluteTimeSec);
    carrierDelayPhase = exp(-1j * 2 * pi * ofdmParams.fc * tauSec);

    atomMatrix = carrierDelayPhase * (dopplerPhase .* delayedTimeSymbols);
    atom = atomMatrix(:);
    assert(isequal(size(atom), [Nc * numSensingSymbols 1]), ...
        'ICI-aware 目标原子维度错误。');
    assert(all(isfinite(atom)), 'ICI-aware 目标原子包含 NaN 或 Inf。');
end
