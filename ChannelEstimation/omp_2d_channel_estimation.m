function [estimatedPathGain, estimatedDelaySec, estimatedBetaHz, ...
    supportIndex, residualHistory, estimatedPilotSignal] = ...
    omp_2d_channel_estimation(Ypilot, dictionary, tauGridSec, ...
    betaGridHz, sparsityK, relativeResidualTolerance)
%OMP_2D_CHANNEL_ESTIMATION 使用标准 OMP 估计稀疏 delay-Doppler 路径。
%
% 输入：
%   Ypilot                   - [Npilot,1]，接收导频观测
%   dictionary               - [Npilot,Ntau*Nbeta]，未归一化字典
%   tauGridSec               - [Ntau,1]，时延网格，单位 s
%   betaGridHz               - [Nbeta,1]，残余 CFO 网格，单位 Hz
%   sparsityK                - 标量，最大 OMP 迭代数/路径数
%   relativeResidualTolerance- 标量，相对初始残差停止阈值
%
% 输出：
%   estimatedPathGain    - [Khat,1]，当前完整支撑上的联合复数 LS 增益
%   estimatedDelaySec    - [Khat,1]，估计路径时延，单位 s
%   estimatedBetaHz      - [Khat,1]，估计残余 CFO，单位 Hz
%   supportIndex         - [Khat,1]，字典列索引，按选取顺序排列
%   residualHistory      - [Khat+1,1]，初始及每轮残差二范数
%   estimatedPilotSignal - [Npilot,1]，最终支撑重构的导频观测
%
% 算法是标准 OMP：归一化相关峰选择、支撑扩展、联合 LS、残差更新。
% 最终复增益不使用单次内积。字典列顺序必须与
% build_2d_delay_doppler_dictionary 一致：beta 外层、tau 内层。

    Ypilot = Ypilot(:);
    tauGridSec = tauGridSec(:);
    betaGridHz = betaGridHz(:);

    [numPilotRows, numAtoms] = size(dictionary);
    numDelayGrid = numel(tauGridSec);
    numDopplerGrid = numel(betaGridHz);
    if numel(Ypilot) ~= numPilotRows
        error('omp_2d_channel_estimation:ObservationSizeMismatch', ...
            'Ypilot 长度必须等于字典行数。');
    end
    if numAtoms ~= numDelayGrid * numDopplerGrid
        error('omp_2d_channel_estimation:DictionarySizeMismatch', ...
            '字典列数必须等于 Ntau*Nbeta。');
    end
    validateattributes(sparsityK, {'numeric'}, ...
        {'scalar', 'integer', 'positive', '<=', numPilotRows});
    validateattributes(relativeResidualTolerance, {'numeric'}, ...
        {'scalar', 'real', 'nonnegative', 'finite'});

    atomNorm = sqrt(sum(abs(dictionary).^2, 1)).';
    initialResidualNorm = norm(Ypilot);
    residual = Ypilot;
    supportIndex = zeros(sparsityK, 1);
    residualHistory = zeros(sparsityK + 1, 1);
    residualHistory(1) = initialResidualNorm;
    for iterationIndex = 1:sparsityK
        normalizedCorrelation = abs(dictionary' * residual) ./ atomNorm;
        if iterationIndex > 1
            normalizedCorrelation(supportIndex(1:iterationIndex - 1)) = -Inf;
        end

        [~, selectedIndex] = max(normalizedCorrelation);
        supportIndex(iterationIndex) = selectedIndex;

        selectedAtoms = dictionary(:, supportIndex(1:iterationIndex));
        estimatedPathGain = selectedAtoms \ Ypilot;
        estimatedPilotSignal = selectedAtoms * estimatedPathGain;
        residual = Ypilot - estimatedPilotSignal;
        residualHistory(iterationIndex + 1) = norm(residual);

        if residualHistory(iterationIndex + 1) <= ...
                relativeResidualTolerance * max(initialResidualNorm, eps)
            break;
        end
    end

    numSelected = iterationIndex;
    supportIndex = supportIndex(1:numSelected);
    residualHistory = residualHistory(1:numSelected + 1);
    selectedAtoms = dictionary(:, supportIndex);
    estimatedPathGain = selectedAtoms \ Ypilot;
    estimatedPilotSignal = selectedAtoms * estimatedPathGain;

    delayGridIndex = mod(supportIndex - 1, numDelayGrid) + 1;
    dopplerGridIndex = floor((supportIndex - 1) / numDelayGrid) + 1;
    estimatedDelaySec = tauGridSec(delayGridIndex);
    estimatedBetaHz = betaGridHz(dopplerGridIndex);
end
