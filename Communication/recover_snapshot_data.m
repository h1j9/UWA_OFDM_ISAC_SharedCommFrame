function recovery = recover_snapshot_data(H, Ydata, noiseVariance, config)
%RECOVER_SNAPSHOT_DATA Full-matrix MMSE, decisions, decoding and remapping.
% dDataHat is reconstructed in the same complete frequency-domain grid as
% the transmitted dData. It is never a bit vector or a reduced carrier list.

    requiredFields = {'Nc', 'pilotIndex', 'dataIndex', 'pilotValue', ...
        'modOrder', 'useCoding'};
    for fieldIndex = 1:numel(requiredFields)
        if ~isfield(config, requiredFields{fieldIndex})
            error('recover_snapshot_data:MissingField', ...
                'Missing config field %s.', requiredFields{fieldIndex});
        end
    end
    if ~isfield(config, 'mmseCsiRegularization')
        config.mmseCsiRegularization = 0;
    end
    validateattributes(config.mmseCsiRegularization, {'numeric'}, ...
        {'scalar', 'real', 'nonnegative', 'finite'});

    Nc = config.Nc;
    pilotIndex = config.pilotIndex(:);
    dataIndex = config.dataIndex(:);
    pilotValue = config.pilotValue(:);
    if isscalar(pilotValue) && numel(pilotIndex) > 1
        pilotValue = repmat(pilotValue, numel(pilotIndex), 1);
    end
    assert(isequal(size(H), [Nc Nc]));
    assert(isequal(size(Ydata), [Nc 1]));
    assert(numel(pilotValue) == numel(pilotIndex));

    dDataEqualized = mmse_full_matrix_equalizer(H, Ydata, ...
        noiseVariance, config.mmseCsiRegularization);

    detectedCodedBits = qamdemod(dDataEqualized(dataIndex), ...
        config.modOrder, 'OutputType', 'bit', ...
        'UnitAveragePower', true);
    detectedCodedBits = detectedCodedBits(:);

    if config.useCoding
        requiredCodingFields = {'trellis', 'codeRate', ...
            'viterbiTracebackDepth'};
        for fieldIndex = 1:numel(requiredCodingFields)
            assert(isfield(config, requiredCodingFields{fieldIndex}), ...
                'Missing coding field %s.', requiredCodingFields{fieldIndex});
        end
        decodedInformationBits = vitdec(detectedCodedBits, ...
            config.trellis, config.viterbiTracebackDepth, 'trunc', 'hard');
        reconstructedCodedBits = convenc(decodedInformationBits(:), ...
            config.trellis);
        referenceConstruction = 'decoded_reencode_remodulate';
    else
        decodedInformationBits = detectedCodedBits;
        reconstructedCodedBits = detectedCodedBits;
        referenceConstruction = 'hard_decision_remodulate';
    end
    decodedInformationBits = decodedInformationBits(:);
    reconstructedCodedBits = reconstructedCodedBits(:);
    assert(numel(reconstructedCodedBits) == numel(detectedCodedBits), ...
        'Re-encoded bits must exactly fill the original data carriers.');

    hardDataQam = qammod(detectedCodedBits, config.modOrder, ...
        'InputType', 'bit', 'UnitAveragePower', true);
    reconstructedDataQam = qammod(reconstructedCodedBits, ...
        config.modOrder, 'InputType', 'bit', ...
        'UnitAveragePower', true);
    dDataHard = complex(zeros(Nc, 1));
    dDataHat = complex(zeros(Nc, 1));
    dDataHard(pilotIndex) = pilotValue;
    dDataHard(dataIndex) = hardDataQam;
    dDataHat(pilotIndex) = pilotValue;
    dDataHat(dataIndex) = reconstructedDataQam;

    assert(isequal(size(dDataEqualized), [Nc 1]));
    assert(isequal(size(dDataHard), [Nc 1]));
    assert(isequal(size(dDataHat), [Nc 1]));
    assert(isequal(dDataHard(pilotIndex), pilotValue));
    assert(isequal(dDataHat(pilotIndex), pilotValue));

    recovery.dDataEqualized = dDataEqualized;
    recovery.dDataHard = dDataHard;
    recovery.dDataHat = dDataHat;
    recovery.detectedCodedBits = detectedCodedBits;
    recovery.decodedInformationBits = decodedInformationBits;
    recovery.reconstructedCodedBits = reconstructedCodedBits;
    recovery.hardDataQam = hardDataQam;
    recovery.reconstructedDataQam = reconstructedDataQam;
    recovery.referenceConstruction = referenceConstruction;
    recovery.noiseVariance = noiseVariance;
    recovery.mmseCsiRegularization = config.mmseCsiRegularization;
    recovery.effectiveMmseRegularization = noiseVariance + ...
        config.mmseCsiRegularization;
end
