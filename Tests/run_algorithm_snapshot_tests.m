function validation = run_algorithm_snapshot_tests()
%RUN_ALGORITHM_SNAPSHOT_TESTS Run focused tests for the new default entry.

    testDir = fileparts(mfilename('fullpath'));
    projectRoot = fileparts(testDir);
    originalMatlabPath = path;
    pathCleanup = onCleanup(@() path(originalMatlabPath));
    restoredefaultpath;
    addpath(testDir);
    addpath(projectRoot);
    addpath(fullfile(projectRoot, 'Channel'));
    addpath(fullfile(projectRoot, 'ChannelEstimation'));
    addpath(fullfile(projectRoot, 'Communication'));
    addpath(fullfile(projectRoot, 'Equalization'));
    addpath(fullfile(projectRoot, 'Sensing'));

    validation = test_algorithm_snapshot_invariants();
    assert(validation.pass);
    fprintf('ALGORITHM_SNAPSHOT_TESTS_PASS=1\n');
    fprintf('Snapshot test H-NMSE: %.3e\n', validation.channelNmse);
    fprintf('Snapshot test ICI energy ratio: %.3e\n', ...
        validation.offDiagonalEnergyRatio);
    fprintf('Snapshot sensing residual: %.3e\n', ...
        validation.sensingRelativeResidual);
end
