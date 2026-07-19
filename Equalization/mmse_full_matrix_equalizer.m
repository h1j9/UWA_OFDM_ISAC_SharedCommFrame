function dHat = mmse_full_matrix_equalizer(H, Y, noiseVariance, ...
        csiRegularization)
%MMSE_FULL_MATRIX_EQUALIZER 使用完整 ICI 矩阵进行频域 MMSE 均衡。
%
% 输入：
%   H             - [Nc,Nc]，真实或估计的完整频域 ICI 信道矩阵
%   Y             - [Nc,1]，频域接收向量
%   noiseVariance - 标量，每个频域复样本的噪声方差
%
% 输出：
%   dHat - [Nc,1]，均衡后的频域符号估计
%
% 论文对应：式(26)。不显式计算 inv：
%   dHat = (H^H H + sigma_w^2 I) \ (H^H Y)。
% 输入输出均位于单位化 DFT 定义下。

    if nargin < 4 || isempty(csiRegularization)
        csiRegularization = 0;
    end

    [numRows, numColumns] = size(H);
    if numRows ~= numColumns || numel(Y) ~= numRows
        error('mmse_full_matrix_equalizer:DimensionMismatch', ...
            'H 必须为方阵，且 Y 的长度必须等于 H 的行数。');
    end
    validateattributes(noiseVariance, {'numeric'}, ...
        {'scalar', 'real', 'nonnegative', 'finite'});
    validateattributes(csiRegularization, {'numeric'}, ...
        {'scalar', 'real', 'nonnegative', 'finite'});

    Y = Y(:);
    effectiveRegularization = noiseVariance + csiRegularization;
    regularizedGram = H' * H + ...
        effectiveRegularization * eye(numColumns, 'like', H);
    dHat = regularizedGram \ (H' * Y);
end
