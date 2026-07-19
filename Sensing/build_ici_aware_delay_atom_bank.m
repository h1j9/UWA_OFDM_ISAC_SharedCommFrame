function [delayAtomBank, delayAtomEnergy] = ...
    build_ici_aware_delay_atom_bank(dSense, tauGridSec, ...
    ofdmParams, atomBlockSize)
%BUILD_ICI_AWARE_DELAY_ATOM_BANK 缓存不含 Doppler 的部分时延原子库。
%
% 输出仅为 (Nc*M) x Ntau，而不是完整的
% (Nc*M) x (Ntau*Ndoppler) 感知字典。构造时按 tau block 批量 IFFT，
% 后续匹配滤波和 OMP 再按需乘 Doppler 相位。

    tauGridSec = tauGridSec(:);
    validateattributes(atomBlockSize, {'numeric'}, ...
        {'scalar', 'integer', 'positive', 'finite'});

    Nc = ofdmParams.Nc;
    [numSubcarriers, numSensingSymbols] = size(dSense);
    if numSubcarriers ~= Nc
        error('build_ici_aware_delay_atom_bank:DimensionMismatch', ...
            'dSense 第一维必须等于 Nc。');
    end

    numDelayGrid = numel(tauGridSec);
    subcarrierIndex = (0:Nc - 1).';
    delayAtomBank = complex(zeros(Nc * numSensingSymbols, numDelayGrid));

    for blockStart = 1:atomBlockSize:numDelayGrid
        blockEnd = min(blockStart + atomBlockSize - 1, numDelayGrid);
        blockIndex = blockStart:blockEnd;
        blockDelaySec = tauGridSec(blockIndex).';
        numBlockDelays = numel(blockIndex);

        delayPhase = exp(-1j * 2 * pi * subcarrierIndex * ...
            ofdmParams.deltaF .* blockDelaySec);
        delayedFrequencySymbols = reshape(dSense, ...
            [Nc numSensingSymbols 1]) .* reshape(delayPhase, ...
            [Nc 1 numBlockDelays]);
        delayedTimeSymbols = ifft(delayedFrequencySymbols, Nc, 1) * ...
            sqrt(Nc);
        carrierDelayPhase = exp(-1j * 2 * pi * ofdmParams.fc * ...
            blockDelaySec);
        delayedTimeSymbols = delayedTimeSymbols .* reshape( ...
            carrierDelayPhase, [1 1 numBlockDelays]);
        delayAtomBank(:, blockIndex) = reshape(delayedTimeSymbols, ...
            [Nc * numSensingSymbols numBlockDelays]);
    end

    delayAtomEnergy = sum(abs(delayAtomBank).^2, 1).';
    if any(delayAtomEnergy <= eps | ~isfinite(delayAtomEnergy))
        error('build_ici_aware_delay_atom_bank:InvalidAtomEnergy', ...
            '部分时延原子库中存在零能量或非有限原子。');
    end
end
