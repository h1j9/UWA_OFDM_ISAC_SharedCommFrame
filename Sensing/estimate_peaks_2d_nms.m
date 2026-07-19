function [selectedLinearIndices, delayIndices, dopplerIndices] = ...
    estimate_peaks_2d_nms(matchMap, numTargets, ...
    nmsTauBins, nmsDopplerBins)
%ESTIMATE_PEAKS_2D_NMS 用二维非极大值抑制提取互不重复的目标峰。

    validateattributes(numTargets, {'numeric'}, ...
        {'scalar', 'integer', 'positive', '<=', numel(matchMap)});
    validateattributes(nmsTauBins, {'numeric'}, ...
        {'scalar', 'integer', 'nonnegative'});
    validateattributes(nmsDopplerBins, {'numeric'}, ...
        {'scalar', 'integer', 'nonnegative'});

    [numDelayGrid, numDopplerGrid] = size(matchMap);
    workingMap = real(matchMap);
    workingMap(~isfinite(workingMap)) = -Inf;
    selectedLinearIndices = zeros(numTargets, 1);
    delayIndices = zeros(numTargets, 1);
    dopplerIndices = zeros(numTargets, 1);

    for targetIndex = 1:numTargets
        [peakValue, peakLinearIndex] = max(workingMap(:));
        if ~isfinite(peakValue)
            error('estimate_peaks_2d_nms:InsufficientPeaks', ...
                'NMS 屏蔽后没有足够的有限候选峰。');
        end
        [delayIndex, dopplerIndex] = ind2sub(size(workingMap), ...
            peakLinearIndex);
        selectedLinearIndices(targetIndex) = peakLinearIndex;
        delayIndices(targetIndex) = delayIndex;
        dopplerIndices(targetIndex) = dopplerIndex;

        delayRange = max(1, delayIndex - nmsTauBins): ...
            min(numDelayGrid, delayIndex + nmsTauBins);
        dopplerRange = max(1, dopplerIndex - nmsDopplerBins): ...
            min(numDopplerGrid, dopplerIndex + nmsDopplerBins);
        workingMap(delayRange, dopplerRange) = -Inf;
    end
end
