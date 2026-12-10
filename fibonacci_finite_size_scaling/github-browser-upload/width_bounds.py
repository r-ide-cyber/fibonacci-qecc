"""Exact worst-case erasure guarantees over every cyclic window width.

For one known window, identical classical marginals on its whole width imply
identical classical marginals on each subset. If no distinct support words
coincide on the complement of an erasure, no off-diagonal matrix element can
survive the partial trace. These are sufficient conditions for exact KL.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from recoverability_kl import LogicalPair, equal_normalized_counts, require_int


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'comparison_results' / '227e92978483d41d' / 'lmax.csv'
WIDTHS = tuple(range(20, 101, 10))
ERASURES = (1, 2, 5, *range(10, 101, 10))


def certify_capacity(model, lmax, failed_shape, failed_distance):
    """Recheck KL witnesses and prove the intermediate plateau for this seed."""
    N = model.N
    d = failed_distance
    if not 1 <= lmax < d <= N // 2:
        raise ValueError('Expected L_max < first failed pair distance <= N/2')
    if min(failed_shape) != 0 or max(failed_shape) != lmax:
        raise ValueError('Witness must span the first failing window.')
    if not model.evaluate(range(lmax))['KL_correctable']:
        raise ValueError('Saved maximum contiguous success did not reproduce.')
    if model.evaluate(range(lmax + 1))['KL_correctable'] or model.evaluate(failed_shape)['KL_correctable']:
        raise ValueError('Saved first failing window or smaller witness did not reproduce.')
    if not model.evaluate([0])['KL_correctable']:
        raise ValueError('One-site guarantee did not reproduce.')
    for delta in range(1, d + 1):
        if model.evaluate((0, delta))['KL_correctable'] != (delta < d):
            raise ValueError(f'First failing pair distance inconsistent at distance {delta}.')

    # Use the first d sites, with site zero the highest bit in the existing evaluator.
    window_mask = ((1 << d) - 1) << (N - d)
    complement_mask = ((1 << N) - 1) ^ window_mask
    counts = [Counter(word & window_mask for word in words)
              for words in (model.words0, model.words1)]
    if not equal_normalized_counts(counts[0], len(model.words0), counts[1], len(model.words1)):
        raise ValueError('Whole-window classical marginals differ; capacity needs a different proof.')
    groups = defaultdict(list)
    for logical, words in enumerate((model.words0, model.words1)):
        for index, word in enumerate(words):
            groups[word & complement_mask].append((logical, index, word))
    minimum, example, pairs = None, None, 0
    for group in groups.values():
        for (a, i, x), (b, j, y) in combinations(group, 2):
            pairs += 1
            diff = x ^ y
            distance = diff.bit_count()
            if minimum is None or distance < minimum:
                minimum = distance
                example = dict(orbit_indices=[[a, i], [b, j]],
                               difference_sites=[s for s in range(d) if diff & (1 << (N-1-s))])
    # Every E smaller than this distance has zero coherence terms and zero
    # cross block. The equal marginals above then give the remaining KL condition.
    if minimum != len(failed_shape):
        raise ValueError('Witness and minimum distance do not certify the same capacity.')
    return dict(N=N, inflation_n=model.inflation_n, seed_0=model.seed_0, seed_1=model.seed_1,
                L_max=lmax, full_window_success_sites=[0, lmax - 1],
                contiguous_failure_sites=sorted(failed_shape), full_window_next_failed=True,
                d2=d, first_failed_pair=[0, d], shorter_pair_distances_checked=d-1,
                orbit_sizes=[len(model.words0), len(model.words1)],
                equal_classical_marginals_at_width=d, distinct_window_words=[len(c) for c in counts],
                agreeing_complement_pairs=pairs, minimum_distance=minimum,
                minimum_pair_example=example, intermediate_m100=minimum-1)


def _selection_summary(rows):
    success = [N for N, status in rows if status == 'proven']
    first = min(success, default=None)
    unresolved = [N for N, status in rows if status == 'unresolved' and (first is None or N < first)]
    return dict(first_proven_N=first, smaller_unresolved_N=json.dumps(sorted(unresolved)))


def _status(row, m):
    if m <= row.m100_lower:
        return 'proven'
    return 'refuted' if m > row.m100_upper else 'unresolved'


def minimum_sizes(bounds, widths=WIDTHS, erasures=ERASURES):
    """Smallest certified N on the tested grid for each valid absolute (W, m)."""
    rows = []
    for W in widths:
        group = bounds[bounds.W == W]
        for m in erasures:
            if m <= W:
                statuses = [(r.N, _status(r, m)) for r in group.itertuples(index=False)]
                rows.append(dict(W=W, m=m, **_selection_summary(statuses),
                                 eligible_N=json.dumps(sorted(N for N, _ in statuses))))
    return pd.DataFrame(rows).astype({'first_proven_N': 'Int64'})


def select_requirement(bounds, rho, m):
    """Evaluate W_req=max(m,ceil(rho*N)) at each tested N; supply rho as a fraction or decimal."""
    rho = Fraction(str(rho))
    m = require_int(m, 'm', 1)
    if not 0 <= rho <= 1:
        raise ValueError('rho must lie in [0, 1].')
    rows = []
    for N, group in bounds.groupby('N', sort=True):
        N = int(N)
        W = max(m, ceil(rho * N))
        row = group[group.W == W]
        if W <= N and len(row) != 1:
            raise ValueError(f'Missing or duplicate capacity for N={N}, W={W}.')
        bound = next(row.itertuples(index=False), None)
        rows.append(dict(rho=float(rho), rho_exact=str(rho), m=m, N=N, W_req=W,
                         W_over_N=W/N if W <= N else None,
                         m100_lower=bound.m100_lower if bound else None,
                         m100_upper=bound.m100_upper if bound else None,
                         status=_status(bound, m) if bound else 'infeasible'))
    result = pd.DataFrame(rows).assign(**_selection_summary([(r['N'], r['status']) for r in rows]))
    return result.astype({'first_proven_N': 'Int64', 'm100_lower': 'Int64', 'm100_upper': 'Int64'})


def build_bounds(output_dir=None):
    """Write full-width bounds and threshold queries. Return the three dataframes."""
    dest = Path(output_dir) if output_dir is not None else ROOT / 'width_sweep_results'
    dest.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(SOURCE, dtype={'seed_0': str, 'seed_1': str})
    if source.N.duplicated().any() or len(source[['seed_0','seed_1']].drop_duplicates()) != 1:
        raise ValueError('This comparison must contain one seed pair and unique sizes.')
    evidence, rows = [], []
    for r in source.itertuples(index=False):
        model = LogicalPair(r.seed_0, r.seed_1, r.inflation_n)
        if model.N != r.N:
            raise ValueError('Wrong system size in saved KL data.')
        i, j = json.loads(r.ring_witness_absolute)
        d = min((i - j) % r.N, (j - i) % r.N)
        witness = json.loads(r.contiguous_failure_witness_relative)
        cert = certify_capacity(model, r.L_max, witness, d)
        evidence.append(cert)
        for W in range(1, model.N + 1):
            if W <= r.L_max:
                value, lower, upper = W, 'whole_window_KL', 'window_cardinality'
            elif W <= d:
                value, lower, upper = cert['intermediate_m100'], 'classical_marginals_and_distance', 'contained_failure_shape'
            else:
                value, lower, upper = 1, 'single_site_KL', 'contained_failure_pair'
            rows.append(dict(N=r.N, W=W, L_max=r.L_max, d2=d, m100_lower=value, m100_upper=value,
                             m100_exact=value, W_over_N=W/r.N, m100_lower_over_N=value/r.N,
                             m100_upper_over_N=value/r.N, m100_lower_over_W=value/W,
                             m100_upper_over_W=value/W, lower_basis=lower, upper_basis=upper))
    bounds = pd.DataFrame(rows)
    thresholds = minimum_sizes(bounds)
    requirements = select_requirement(bounds, '0.25', 90)
    manifest = dict(source_lmax_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                    index='0-based from left. Window indices are 0 through W-1. Endpoint pairs are inclusive.',
                    proof=('Constant normalized classical histograms at W=d2 imply equal marginals on its subsets. '
                           'Distinct support words agreeing outside that window differ in at least minimum_distance sites. '
                           'For fewer erased sites no distinct words coincide on the kept sites, so the cross block '
                           'and all intra-orbit coherences vanish. The contained KL failure sets the matching upper bound. '
                           'Translated windows are equivalent by cyclic orbit invariance.'), certificates=evidence)
    with TemporaryDirectory(dir=dest) as temporary:
        stage = Path(temporary)
        for name, table in [('bounds', bounds), ('thresholds', thresholds), ('requirements', requirements)]:
            table.to_csv(stage / f'{name}.csv', index=False)
        (stage / 'bound_evidence.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        for path in sorted(stage.iterdir()):
            path.replace(dest / path.name)
    return bounds, thresholds, requirements


if __name__ == '__main__':
    build_bounds()
