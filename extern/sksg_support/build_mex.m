% Compile the SKSG MEX files. Run with pwd set to extern/SKSG.
%
% Invoked by extern/setup_scripts/setup_sksg.sh. Uses the function form of mex
% so that CFLAGS reaches the compiler intact -- the command form would have to
% survive both bash and MATLAB quoting.

flags = 'CFLAGS=$CFLAGS -O3 -std=c11';

% spectralGen.m:222 calls fiedRoundEigScore_2, but upstream only ships
% fiedRoundEigScore.c. The mexFunction signature matches the call site exactly
% (9 inputs, 4 outputs), so this is purely a naming discrepancy -- we compile
% the shipped source under the name the .m file actually looks for.
% heap.c supplies the unpublished modified min-heap; see extern/sksg_support/heap.h.
mex('-output', 'fiedRoundEigScore_2', flags, 'fiedRoundEigScore.c', 'heap.c');

mex(flags, 'genEqualityConstraints.c');

% Fail loudly rather than leaving a half-built tree for the wrapper to trip over.
built = {['fiedRoundEigScore_2.' mexext], ['genEqualityConstraints.' mexext]};
for i = 1:numel(built)
    assert(isfile(built{i}), 'SKSG build: expected %s, not found', built{i});
end
fprintf('SKSG MEX build OK: %s\n', strjoin(built, ', '));
