function dictionary = build_2d_delay_doppler_dictionary(dPilot, pilotIndex, ...
    tauGridSec, betaGridHz, carrierFrequencyHz, ...
    subcarrierSpacingHz, sampleRateHz)
%BUILD_2D_DELAY_DOPPLER_DICTIONARY 构造标准 2D-OMP 导频字典。
%
% 输入：
%   dPilot                   - [Nc,1]，完整已知训练 OFDM 频域符号
%   pilotIndex               - [Npilot,1]，被观测的导频子载波索引
%   tauGridSec               - [Ntau,1]，候选时延网格，单位 s
%   betaGridHz               - [Nbeta,1]，候选残余 CFO 网格，单位 Hz
%   carrierFrequencyHz       - 标量，载频 f_c，单位 Hz
%   subcarrierSpacingHz      - 标量，子载波间隔 Delta f，单位 Hz
%   sampleRateHz             - 标量，复基带采样率 f_s，单位 Hz
%
% 输出：
%   dictionary - [Npilot,Ntau*Nbeta]，未归一化复数字典
%
% 论文对应：式(15)–(17)的传统 2D-OMP baseline。每个原子为
%   Ppilot * F * D(beta) * F^H * B(tau) * dPilot。
% 本实现还把已知载频时延相位 exp(-j*2*pi*f_c*tau) 放入原子，因此
% OMP 联合 LS 输出直接对应未吸收载频相位的原始复路径增益 A_p。
% 采用单位化 IFFT/FFT。列顺序为：每个 beta 块内遍历全部 tau。

    dPilot = dPilot(:);
    pilotIndex = pilotIndex(:);
    tauGridSec = tauGridSec(:);
    betaGridHz = betaGridHz(:);

    numSubcarriers = numel(dPilot);
    numPilots = numel(pilotIndex);
    numDelayGrid = numel(tauGridSec);
    numDopplerGrid = numel(betaGridHz);

    if any(pilotIndex < 1 | pilotIndex > numSubcarriers | ...
            pilotIndex ~= round(pilotIndex))
        error('build_2d_delay_doppler_dictionary:InvalidPilotIndex', ...
            'pilotIndex 必须是 1 到 Nc 之间的整数索引。');
    end

    subcarrierIndex = (0:numSubcarriers - 1).';
    sampleIndex = (0:numSubcarriers - 1).';

    % 一次生成全部候选时延对应的 F^H*B(tau)*dPilot。
    delayPhase = exp(-1j * 2 * pi * subcarrierIndex * ...
        subcarrierSpacingHz .* tauGridSec.');
    delayedFrequencySymbols = dPilot .* delayPhase;
    delayedTimeSymbols = ifft(delayedFrequencySymbols, ...
        numSubcarriers, 1) * sqrt(numSubcarriers);
    carrierDelayPhase = exp(-1j * 2 * pi * carrierFrequencyHz * ...
        tauGridSec).';
    delayedTimeSymbols = carrierDelayPhase .* delayedTimeSymbols;

    dictionary = complex(zeros(numPilots, numDelayGrid * numDopplerGrid));
    for dopplerIndex = 1:numDopplerGrid
        dopplerPhase = exp(1j * 2 * pi * betaGridHz(dopplerIndex) * ...
            sampleIndex / sampleRateHz);
        candidateTimeSignals = dopplerPhase .* delayedTimeSymbols;
        candidateFrequencySignals = fft(candidateTimeSignals, ...
            numSubcarriers, 1) / sqrt(numSubcarriers);

        columnRange = (dopplerIndex - 1) * numDelayGrid + ...
            (1:numDelayGrid);
        dictionary(:, columnRange) = ...
            candidateFrequencySignals(pilotIndex, :);
    end

    atomNorm = sqrt(sum(abs(dictionary).^2, 1));
    if any(atomNorm <= eps)
        error('build_2d_delay_doppler_dictionary:ZeroAtom', ...
            '字典中出现零范数原子，请检查导频位置和值。');
    end
end
