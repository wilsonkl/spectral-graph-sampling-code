function [x, fval, exitflag, output, lambda] = cplexlp(f, Aineq, bineq, Aeq, beq, lb, ub, x0, options)
%CPLEXLP Shim mapping IBM ILOG CPLEX's cplexlp onto MATLAB's linprog.
%
%   spectralGen.m calls cplexlp at two sites (genTemplate line 80,
%   genFractionalLp line 117). CPLEX is an undocumented dependency -- it is not
%   mentioned anywhere in the SKSG README -- and IBM discontinued the CPLEX
%   MATLAB connector, so it cannot simply be installed. linprog (Optimization
%   Toolbox) is a drop-in: the positional signatures agree exactly,
%
%       cplexlp(f, Aineq, bineq, Aeq, beq, lb, ub, x0, options)
%       linprog(f, A,     b,     Aeq, beq, lb, ub,     options)
%
%   and both return [x, fval, exitflag, output, lambda]. x0 has no linprog
%   equivalent and is ignored (linprog's default algorithm does not accept a
%   start point); neither SKSG call site passes one.
%
%   Only x is actually consumed at either call site -- fval, exitflag, output
%   and lambda are captured into unused variables -- so differences in
%   exitflag encoding or the lambda struct between the two solvers do not
%   affect SKSG's behaviour.
%
%   CAVEAT: these LPs are degenerate, so linprog may return a different vertex
%   of the optimal face than CPLEX would. Both are optimal, but the downstream
%   construction uses x directly, so generated graphs need not match the
%   paper's bit-for-bit. See SKSG_README.md.

if nargin < 4, Aeq = []; end
if nargin < 5, beq = []; end
if nargin < 6, lb  = []; end
if nargin < 7, ub  = []; end
if nargin < 9, options = []; end

% Algorithm pinned to dual-simplex -- stated explicitly rather than left to
% linprog's default, so the choice is reproducible if that default ever moves.
% This is the closest available match to CPLEX, whose default is also a dual
% simplex, and it is a simplex method that the downstream construction is
% evidently written to expect: genTemplate feeds x(1:n) in as square-root
% degrees, and a simplex VERTEX behaves very differently there from an interior
% point.
%
% We tried interior-point instead, because simplex stalls on the (structurally
% singular, see below) genTemplate LP for Grid 900. It solved that instance in
% 2.9 s versus a 300 s failure -- but it roughly halved SKSG's success rate
% elsewhere, because the analytic-centre solution is not what the downstream
% stages tolerate:
%
%     dataset   dual-simplex   interior-point
%     Airport      0/2/98         0/7/93
%     Email        1/1/98        ~0/54/45   (31 complex-valued, 23 infeasible)
%
% Rescuing one dataset by degrading six understates the competing method, so we
% keep simplex and report the failures instead. Where the LP defeats the solver
% the honest reading is that the problem is ill-posed, not that we needed a
% cleverer solver: LQ = Q*Lambda*Q' with Q orthogonal, so LQ carries the
% exemplar's normalized-Laplacian spectrum exactly -- including its zero
% eigenvalue. LQ is therefore SINGULAR BY CONSTRUCTION for every connected
% input (measured cond(LQ) = 1.5e15 to 6.9e16 across all eight datasets), and
% Aeq = [LQ, -I, 0] inherits it. See SKSG_README.md.
%
% Display off: these LPs are solved once per generated graph, so the default
% per-solve banner would flood the logs and pollute timing runs.
if isempty(options)
    options = optimoptions('linprog', 'Display', 'off', ...
                           'Algorithm', 'dual-simplex-highs');
else
    options = optimoptions(options, 'Display', 'off', ...
                           'Algorithm', 'dual-simplex-highs');
end

[x, fval, exitflag, output, lambda] = ...
    linprog(f, Aineq, bineq, Aeq, beq, lb, ub, options);

% SKSG ignores exitflag at both call sites and indexes straight into x, so a
% failed solve surfaces later as an opaque "Index exceeds array bounds" deep in
% genFractionalLp. Warn here instead -- a silently unsolved LP would otherwise
% propagate into published numbers.
if exitflag ~= 1
    warning('cplexlp:notOptimal', ...
            'linprog exitflag=%d (%s); numel(x)=%d', ...
            exitflag, output.message, numel(x));
end
end
