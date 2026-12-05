#!/usr/bin/env python

import os
import sys 
import json
# Scripts live in this table's directory but are run from the repo root. Put
# both the repo root (for the expt_common package) and this directory (for
# params) on sys.path, resolved from __file__ so it holds however the script is
# invoked. This must precede the local imports below, because params itself
# imports expt_common.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt

outfile = './table1_quality/tex/table_comparisons.tex'


def _has_status(method):
    """True for the one method whose draws can time out or fail: SKSG."""
    return method.get('kind') == 'sksg'


# Minimum successful SKSG draws for its fidelity/diversity means to be shown.
# Below this the means are averages over too few samples to trust, so the cells
# are rendered as '-' while the t/f/s status column still reports the counts.
SKSG_MIN_SUCCESSES = 3


def _sksg_enough_successes(status):
    """True when SKSG's 't/f/s' status shows >= SKSG_MIN_SUCCESSES successes."""
    if not status:
        return False
    try:
        succeeded = int(status.split('/')[2])
    except (IndexError, ValueError):
        return False
    return succeeded >= SKSG_MIN_SUCCESSES


def _ncols(method):
    """Columns this method occupies: fidelity, diversity, and status for SKSG."""
    return 3 if _has_status(method) else 2


def _is_cell(method):
    """True for CELL, which is pulled to the left of the table."""
    return method.get('kind') == 'netgan'


def ordered_methods():
    """Column order for the table: CELL first (immediately after $\\lambda_2$),
    then the remaining methods in their experiment_params order."""
    cell = [m for m in expt.methods if _is_cell(m)]
    rest = [m for m in expt.methods if not _is_cell(m)]
    return cell + rest


def writeHeader():
    with open(outfile, 'w') as f:

        f.write(r'\resizebox{\textwidth}{!}{')

        # Not a uniform 2-columns-per-method grid: SKSG carries a third,
        # SKSG-only status column (timeouts/infeasible/successful), because it
        # is the one method whose draws can fail or exceed the effort bar. Every
        # span and rule below is derived from _ncols() so header and body cannot
        # drift apart.
        methods = ordered_methods()
        column_spec = ''.join(
            ['l'] +  # dataset name
            ['c'] +  # algebraic connectivity
            ['c' * _ncols(m) for m in methods]
        )
        f.write(r'\begin{tabular}{' + column_spec + '}\n')
        f.write('\\toprule\n')

        # first header row: empty above Dataset; the lambda_2 column is the
        # exemplar graph G*, so label it there.
        f.write(r'& $G_{*}$ & ')
        spans = []
        for method in methods:
            name = method['column']
            if name in expt.cites:
                text = name + r'~\cite{' + expt.cites[name] + '}'
            else:
                text = name
            spans.append(r'\multicolumn{' + str(_ncols(method)) + r'}{c}{'
                         + text + '}')
        f.write(' & '.join(spans))

        # cmidrules under each method's block (must go on the end of the line
        # above). Methods start at column 3; widths vary, so walk them.
        f.write(r' \\')
        col = 3
        for method in methods:
            width = _ncols(method)
            f.write(r'\cmidrule(lr){' + f'{col}-{col + width - 1}' + '}')
            col += width
        f.write('\n')

        # second header row
        f.write('Dataset & ')
        f.write(r'$\lambda_2$')
        for method in methods:
            if _has_status(method):
                # t/f/s = timed out / failed / succeeded, out of the draws
                # attempted. Leads the SKSG block; explained in the caption.
                f.write(r' & t/f/s')
            f.write(r' & $\|\delta \Lambda_3\|$ & $\|G\|_{G^*}$')
        f.write('\\\\\n')
        f.write('\\midrule\n')

def _fmt(value, fmt):
    """Format a metric value, or an empty cell when it's missing."""
    return format(value, fmt) if value is not None else ''


def _fmt_sci(value):
    """One-significant-figure scientific notation, compact: 0.0274 -> '3e-2'."""
    if value is None:
        return ''
    mantissa, exponent = f'{value:.0e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


def _shown_fidelity(method, cell):
    """The fidelity value this cell will actually print, or None when it shows
    no number: a missing result, or an SKSG cell below the success threshold
    (rendered '-'). Only cells that show a number can win the row underline.
    """
    if _has_status(method) and not _sksg_enough_successes(cell.get('sksg_status')):
        return None
    return cell.get('delta_lambda3_mean')


def _fmt_fidelity(value, underline):
    """Format a fidelity value, underlining it when it's the row's best."""
    text = _fmt(value, '.2f')
    if underline and text:
        return r'\underline{' + text + '}'
    return text


def _rounded_fidelity(value):
    """Fidelity value rounded to the precision actually shown ('.2f'), so
    ties are detected on the rendered digits rather than full float
    precision. Two values that print identically (e.g. 0.123 and 0.124,
    both '0.12') should both be underlined as row bests."""
    return round(value, 2) if value is not None else None


def writeBody():

    # read the json with dataset stats
    with open(expt.graph_stats_json, 'r') as f:
        dataset_stats = json.load(f)

    # read the json with per-(dataset, method) results, if it exists yet
    if os.path.isfile(expt.results_json):
        with open(expt.results_json, 'r') as f:
            results = json.load(f)
    else:
        results = {}

    methods = ordered_methods()
    with open(outfile, 'a') as f:
        for kGroup, grouping in enumerate(expt.dataset_groupings):
            for dataset in grouping:

                # write one row
                f.write(r'\textsc{' + dataset.replace('_', '\\_') + '}')
                # algebraic connectivity ($\lambda_2$)
                if dataset in dataset_stats:
                    ac = dataset_stats[dataset].get('algebraic_connectivity')
                    f.write(' & ' + _fmt_sci(ac))
                else:
                    f.write(' &')

                # per-method metric cells, in the same column order as the header
                dataset_results = results.get(dataset, {})
                cells = [(m, dataset_results.get(m['key'], {})) for m in methods]

                # Best (lowest) spectral fidelity in this row, used to underline.
                # Cells showing no number ('-'/missing) cannot win. Compared at
                # the rounded, rendered precision so cells that print the same
                # digits (a tie in the table, even if not in full float
                # precision) are all underlined together.
                candidates = [_rounded_fidelity(_shown_fidelity(m, c)) for m, c in cells]
                candidates = [v for v in candidates if v is not None]
                best_fidelity = min(candidates) if candidates else None

                for method, cell in cells:
                    fidelity = _rounded_fidelity(_shown_fidelity(method, cell))
                    underline = (best_fidelity is not None
                                 and fidelity == best_fidelity)
                    if _has_status(method):
                        # SKSG: t/f/s counts lead the block, then the means --
                        # but only report the means when enough draws succeeded;
                        # otherwise dash the two metric cells.
                        status = cell.get('sksg_status')
                        f.write(' & ' + (status if status else ''))
                        if _sksg_enough_successes(status):
                            f.write(' & ' + _fmt_fidelity(cell.get('delta_lambda3_mean'), underline))
                            f.write(' & ' + _fmt(cell.get('seminorm_mean'), '.2f'))
                        else:
                            f.write(' & -')
                            f.write(' & -')
                    else:
                        f.write(' & ' + _fmt_fidelity(cell.get('delta_lambda3_mean'), underline))
                        f.write(' & ' + _fmt(cell.get('seminorm_mean'), '.2f'))

                f.write(' \\\\\n')

            # seperator between dataset groupings
            if kGroup != len(expt.dataset_groupings) - 1:
                f.write('\\midrule\n')

        

def writeFooter():
    with open(outfile, 'a') as f:
        f.write('\\bottomrule\n')
        f.write(r'\end{tabular}}' + '\n') # extra } for resize box


def main():

    if os.path.isfile(outfile):
        os.remove(outfile)

    writeHeader()
    writeBody()
    writeFooter()

    print(f'Wrote comparisons table to {outfile}')


if __name__ == '__main__':
    main()