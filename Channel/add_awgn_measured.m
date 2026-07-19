function [noisySignal, noiseVariance, noise] = add_awgn_measured( ...
    cleanSignal, snrDb)
%ADD_AWGN_MEASURED 按输入信号实测平均功率加入复 AWGN。
%
% 输入：
%   cleanSignal - 任意维度复信号
%   snrDb       - 标量，目标 SNR，单位 dB
%
% 输出：
%   noisySignal   - 与 cleanSignal 同维度
%   noiseVariance - 标量，每个复样本的噪声方差 E{|w|^2}
%   noise         - 与 cleanSignal 同维度的圆对称复高斯噪声
%
% 关键假设：SNR = mean(|signal|^2)/noiseVariance。单位化 FFT 保持噪声
% 方差，因此该 noiseVariance 可直接用于频域 MMSE。无对应特定论文公式。

    validateattributes(snrDb, {'numeric'}, {'scalar', 'real', 'finite'});
    signalPower = mean(abs(cleanSignal(:)).^2);
    if signalPower <= 0 || ~isfinite(signalPower)
        error('add_awgn_measured:InvalidSignalPower', ...
            '输入信号功率必须为正有限值。');
    end

    noiseVariance = signalPower / (10^(snrDb / 10));
    noise = sqrt(noiseVariance / 2) * ...
        (randn(size(cleanSignal)) + 1j * randn(size(cleanSignal)));
    noisySignal = cleanSignal + noise;
end
