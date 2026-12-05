function sksg_run(gmlPath, warmupGml, outDir, numOptSteps, numGraphs, optFlag, seed, numThreads, resultJson)
%SKSG_RUN Batch driver for spectralGen, invoked by sksg_wrapper.py.
%
%   Generates numGraphs samples from gmlPath into outDir as specGen_<i>.csv /
%   specGenNodes_<i>.txt, and writes resultJson describing the run.
%
%   Calls spectralGen once PER SAMPLE rather than handing it numGraphs. Three
%   reasons, all of which matter here:
%     * Failure isolation. spectralGen's own loop is all-or-nothing, and its
%       rounding LP is genuinely infeasible for some draws (see SKSG_README.md
%       section 8) -- one bad draw would otherwise destroy a whole batch.
%     * Per-sample seeding, so any individual sample can be reproduced.
%     * Per-sample timings, which the spread demands: the same dataset has
%       produced 669 s and 1523 s for consecutive graphs.
%   The cost is re-paying spectralGen's per-call setup (read_gml + one dense
%   eig) per sample, which is well under 1% of a graph's generation time at
%   these sizes.
%
%   TIMING: measured with tic/toc around spectralGen only. MATLAB startup here
%   costs ~13 s -- more than a small sample's entire generation -- so timing the
%   subprocess from Python would badly overstate SKSG's cost and flatter our own
%   method by comparison. The wrapper reads gen_time_sec from this JSON.
%   gen_time_sec is the SERIAL-EQUIVALENT total (sum over successful samples),
%   so it stays a valid single-threaded figure even when the caller splits work
%   across concurrent processes.
%
%   spectralGen offers no fit/sample split -- it re-runs the whole pipeline per
%   graph -- so all cost is attributed to sampling, as table3_runtime/run.py already
%   does for SGF.

maxNumCompThreads(numThreads);

if ~isfolder(outDir)
    mkdir(outDir);
end

% Warm-up on a TINY graph: this exists only to pay the one-time MEX load and
% JIT before anything is timed, and that cost is independent of graph size.
% Warming up on the real exemplar would cost a full extra generation per
% process, which is ruinous when the caller fans out across 50 of them.
warmDir = fullfile(outDir, '_warmup');
if isfolder(warmDir)
    rmdir(warmDir, 's');
end
mkdir(warmDir);
try
    spectralGen(warmupGml, warmDir, 1, 1, 0);
catch
    % A warm-up failure is harmless -- the MEX files are loaded either way.
end
rmdir(warmDir, 's');

times = nan(1, numGraphs);
ok = false(1, numGraphs);
errs = cell(1, numGraphs);

for i = 1:numGraphs
    sub = fullfile(outDir, sprintf('_s%06d', i));
    if isfolder(sub)
        rmdir(sub, 's');
    end
    mkdir(sub);
    % Distinct stream per sample, derived from the batch seed, so a sample is
    % reproducible on its own and concurrent chunks never share a stream.
    rng(seed + i - 1, 'twister');
    t = tic;
    try
        spectralGen(gmlPath, sub, numOptSteps, 1, optFlag);
        times(i) = toc(t);
        movefile(fullfile(sub, 'specGen_1.csv'), ...
                 fullfile(outDir, sprintf('specGen_%d.csv', i)));
        movefile(fullfile(sub, 'specGenNodes_1.txt'), ...
                 fullfile(outDir, sprintf('specGenNodes_%d.txt', i)));
        ok(i) = true;
        fprintf('sksg_run: sample %d/%d ok (%.1f s)\n', i, numGraphs, times(i));
    catch e
        times(i) = toc(t);
        errs{i} = e.message;
        fprintf('sksg_run: sample %d/%d FAILED (%.1f s): %s\n', ...
                i, numGraphs, times(i), e.message);
    end
    if isfolder(sub)
        rmdir(sub, 's');
    end
end

failMsgs = errs(~cellfun(@isempty, errs));
result = struct( ...
    'gen_time_sec', sum(times(ok)), ...
    'sample_times_sec', times, ...
    'num_requested', numGraphs, ...
    'num_succeeded', sum(ok), ...
    'succeeded', ok, ...
    'failure_messages', {failMsgs}, ...
    'num_opt_steps', numOptSteps, ...
    'opt_flag', optFlag, ...
    'seed', seed, ...
    'num_threads', numThreads, ...
    'matlab_version', version);

fid = fopen(resultJson, 'w');
if fid < 0
    error('sksg_run:io', 'could not open %s for writing', resultJson);
end
fprintf(fid, '%s', jsonencode(result));
fclose(fid);

fprintf('sksg_run: %d/%d succeeded in %.1f sec\n', ...
        sum(ok), numGraphs, sum(times(ok)));
end
