function transmit = build_snapshot_transmit_vectors(config)
%BUILD_SNAPSHOT_TRANSMIT_VECTORS Build one pilot and one data observation vector.
% The two vectors share the same complete Nc-point frequency grid but are
% separate algorithm-level observations. No pulse index or time evolution is
% introduced here.

    requiredFields = {'Nc', 'pilotIndex', 'dataIndex', 'pilotValue', ...
        'modOrder', 'useCoding'};
    for fieldIndex = 1:numel(requiredFields)
        if ~isfield(config, requiredFields{fieldIndex})
            error('build_snapshot_transmit_vectors:MissingField', ...
                'Missing config field %s.', requiredFields{fieldIndex});
        end
    end

    Nc = config.Nc;
    pilotIndex = config.pilotIndex(:);
    dataIndex = config.dataIndex(:);
    pilotValue = config.pilotValue(:);
    bitsPerQamSymbol = log2(config.modOrder);

    validateattributes(Nc, {'numeric'}, ...
        {'scalar', 'integer', 'positive', 'finite'});
    assert(bitsPerQamSymbol == round(bitsPerQamSymbol), ...
        'modOrder must carry an integer number of bits per symbol.');
    assert(numel(unique(pilotIndex)) == numel(pilotIndex));
    assert(numel(unique(dataIndex)) == numel(dataIndex));
    assert(isempty(intersect(pilotIndex, dataIndex)), ...
        'pilotIndex and dataIndex must be disjoint.');
    assert(all([pilotIndex; dataIndex] >= 1 & ...
        [pilotIndex; dataIndex] <= Nc), 'Subcarrier index out of range.');

    if isscalar(pilotValue) && numel(pilotIndex) > 1
        pilotValue = repmat(pilotValue, numel(pilotIndex), 1);
    end
    assert(numel(pilotValue) == numel(pilotIndex), ...
        'pilotValue must match pilotIndex.');

    numCodedBits = numel(dataIndex) * bitsPerQamSymbol;
    if config.useCoding
        assert(isfield(config, 'trellis') && isfield(config, 'codeRate'), ...
            'Coding requires config.trellis and config.codeRate.');
        numInformationBits = round(numCodedBits * config.codeRate);
    else
        numInformationBits = numCodedBits;
    end

    if isfield(config, 'informationBits') && ...
            ~isempty(config.informationBits)
        informationBits = config.informationBits(:);
        assert(numel(informationBits) == numInformationBits, ...
            'informationBits has the wrong length.');
        assert(all(informationBits == 0 | informationBits == 1), ...
            'informationBits must contain only zero and one.');
    else
        informationBits = randi([0 1], numInformationBits, 1);
    end

    if config.useCoding
        codedBits = convenc(informationBits, config.trellis);
    else
        codedBits = informationBits;
    end
    codedBits = codedBits(:);
    assert(numel(codedBits) == numCodedBits, ...
        'The coded bit stream must exactly fill dataIndex.');

    dataQam = qammod(codedBits, config.modOrder, ...
        'InputType', 'bit', 'UnitAveragePower', true);
    dPilot = complex(zeros(Nc, 1));
    dData = complex(zeros(Nc, 1));
    dPilot(pilotIndex) = pilotValue;
    dData(pilotIndex) = pilotValue;
    dData(dataIndex) = dataQam;
    inactiveIndex = setdiff((1:Nc).', [pilotIndex; dataIndex], 'stable');

    assert(isequal(size(dPilot), [Nc 1]));
    assert(isequal(size(dData), [Nc 1]));
    assert(isequal(dPilot(pilotIndex), pilotValue));
    assert(isequal(dData(pilotIndex), pilotValue));
    assert(all(dPilot(setdiff((1:Nc).', pilotIndex)) == 0));
    assert(all(dData(inactiveIndex) == 0));

    transmit.dPilot = dPilot;
    transmit.dData = dData;
    transmit.informationBits = informationBits;
    transmit.codedBits = codedBits;
    transmit.dataQam = dataQam;
    transmit.pilotIndex = pilotIndex;
    transmit.dataIndex = dataIndex;
    transmit.inactiveIndex = inactiveIndex;
    transmit.numInformationBits = numInformationBits;
    transmit.numCodedBits = numCodedBits;
    transmit.bitsPerQamSymbol = bitsPerQamSymbol;
    transmit.encodingMode = 'single_snapshot_independent_codeword';
    transmit.interleaverMode = 'none';
end
