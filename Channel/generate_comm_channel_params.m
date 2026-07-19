function [pathGain, pathDelaySec, lambdaTrue] = generate_comm_channel_params( ...
    numPaths, meanDelaySpacingSec, maxDelaySec, pathPowerDropDb, ...
    meanLambda, stdLambda)
%GENERATE_COMM_CHANNEL_PARAMS 生成稀疏双扩展通信信道参数。
%
% 用途：
%   按论文仿真设置生成路径间隔、Rayleigh 路径幅度和逐路径 Doppler
%   scaling factor。路径间隔服从均值为 meanDelaySpacingSec 的指数分布，
%   并通过拒绝采样保证最大时延小于 maxDelaySec。
%
% 输入：
%   numPaths               - 标量，通信路径数 P_c
%   meanDelaySpacingSec     - 标量，路径到达间隔均值，单位 s
%   maxDelaySec             - 标量，允许的最大路径时延，单位 s
%   pathPowerDropDb         - 标量，首径到末径的平均功率下降，单位 dB
%   meanLambda, stdLambda   - 标量，Doppler scaling factor 的均值和标准差
%
% 输出：
%   pathGain       - [numPaths,1]，归一化复路径增益，包络为 Rayleigh
%   pathDelaySec   - [numPaths,1]，递增路径时延，单位 s
%   lambdaTrue     - [numPaths,1]，逐路径无量纲 scaling factor
%
% 论文对应：式(4)–(7)及仿真参数段。论文未说明复相位和归一化细节；
% 本实现用圆对称复高斯增益产生 Rayleigh 包络，并令总路径功率为 1。
% 本函数不执行 DFT/IFFT。

    validateattributes(numPaths, {'numeric'}, ...
        {'scalar', 'integer', 'positive'});
    validateattributes(meanDelaySpacingSec, {'numeric'}, ...
        {'scalar', 'positive', 'finite'});
    validateattributes(maxDelaySec, {'numeric'}, ...
        {'scalar', 'positive', 'finite'});

    if numPaths == 1
        pathDelaySec = 0;
    else
        maxAttempts = 1000;
        for attempt = 1:maxAttempts
            uniformSamples = max(rand(numPaths - 1, 1), realmin);
            interArrivalSec = -meanDelaySpacingSec * log(uniformSamples);
            candidateDelaySec = [0; cumsum(interArrivalSec)];
            if candidateDelaySec(end) < maxDelaySec
                pathDelaySec = candidateDelaySec;
                break;
            end
        end

        if ~exist('pathDelaySec', 'var')
            error('generate_comm_channel_params:DelayGenerationFailed', ...
                ['在 %d 次拒绝采样后仍无法满足最大时延约束。' ...
                 '请增大 maxDelaySec 或减小路径数/平均间隔。'], maxAttempts);
        end
    end

    if pathDelaySec(end) > 0
        relativeMeanPower = 10 .^ ( ...
            -pathPowerDropDb * pathDelaySec / pathDelaySec(end) / 10);
    else
        relativeMeanPower = 1;
    end

    pathGain = sqrt(relativeMeanPower / 2) .* ...
        (randn(numPaths, 1) + 1j * randn(numPaths, 1));
    pathGain = pathGain / max(norm(pathGain), eps);

    lambdaTrue = meanLambda + stdLambda * randn(numPaths, 1);
end
