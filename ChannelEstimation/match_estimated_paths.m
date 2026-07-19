function [estimatedIndexForTruePath, delayRmseSec, betaRmseHz, ...
    gainNmse] = match_estimated_paths(pathGainTrue, pathDelayTrueSec, ...
    betaTrueHz, pathGainEstimated, pathDelayEstimatedSec, ...
    betaEstimatedHz, delayScaleSec, betaScaleHz)
%MATCH_ESTIMATED_PATHS 匹配真实路径和估计路径，仅用于性能评估。
%
% 输入的真实和估计路径均为 [K,1]。匹配代价为归一化 delay/beta 平方误差：
%   ((tauHat-tau)/delayScale)^2 + ((betaHat-beta)/betaScale)^2。
% K<=8 时穷举排列以获得全局最小总代价；本项目默认 K=5。
%
% 输出：
%   estimatedIndexForTruePath - [K,1]，每条真实路径对应的估计路径索引
%   delayRmseSec              - 标量，匹配后时延 RMSE，单位 s
%   betaRmseHz                - 标量，匹配后残余 CFO RMSE，单位 Hz
%   gainNmse                  - 标量，匹配后复路径增益 NMSE
%
% 本函数不参与接收机估计，不把真值泄漏给 2D-OMP。

    pathGainTrue = pathGainTrue(:);
    pathDelayTrueSec = pathDelayTrueSec(:);
    betaTrueHz = betaTrueHz(:);
    pathGainEstimated = pathGainEstimated(:);
    pathDelayEstimatedSec = pathDelayEstimatedSec(:);
    betaEstimatedHz = betaEstimatedHz(:);

    numPaths = numel(pathGainTrue);
    if numPaths ~= numel(pathGainEstimated) || ...
            numel(pathDelayTrueSec) ~= numPaths || ...
            numel(betaTrueHz) ~= numPaths || ...
            numel(pathDelayEstimatedSec) ~= numPaths || ...
            numel(betaEstimatedHz) ~= numPaths
        error('match_estimated_paths:PathCountMismatch', ...
            '当前评估要求真实和估计路径数相同。');
    end
    if numPaths > 8
        error('match_estimated_paths:TooManyPaths', ...
            '穷举匹配仅用于 K<=8 的稀疏路径评估。');
    end

    candidatePermutations = perms(1:numPaths);
    totalCost = zeros(size(candidatePermutations, 1), 1);
    for permutationIndex = 1:size(candidatePermutations, 1)
        orderedIndex = candidatePermutations(permutationIndex, :).';
        delayErrorNormalized = (pathDelayEstimatedSec(orderedIndex) - ...
            pathDelayTrueSec) / delayScaleSec;
        betaErrorNormalized = (betaEstimatedHz(orderedIndex) - ...
            betaTrueHz) / betaScaleHz;
        totalCost(permutationIndex) = sum(delayErrorNormalized.^2 + ...
            betaErrorNormalized.^2);
    end

    [~, bestPermutationIndex] = min(totalCost);
    estimatedIndexForTruePath = ...
        candidatePermutations(bestPermutationIndex, :).';

    matchedDelaySec = pathDelayEstimatedSec(estimatedIndexForTruePath);
    matchedBetaHz = betaEstimatedHz(estimatedIndexForTruePath);
    matchedGain = pathGainEstimated(estimatedIndexForTruePath);
    delayRmseSec = sqrt(mean((matchedDelaySec - pathDelayTrueSec).^2));
    betaRmseHz = sqrt(mean((matchedBetaHz - betaTrueHz).^2));
    gainNmse = norm(matchedGain - pathGainTrue)^2 / ...
        max(norm(pathGainTrue)^2, eps);
end
