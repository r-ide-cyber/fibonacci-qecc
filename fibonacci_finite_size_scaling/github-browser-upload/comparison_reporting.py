"""Evidence tables and correction-rate figures for the fixed-window/ring comparison."""
from pathlib import Path
import json
from urllib.parse import quote

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


_MODEL_KEYS = ['pair_id', 'inflation_n', 'N']
_DOMAIN_KEYS = ['scope', 'window_size']


def _nullable_integers(frame, columns):
    for column in columns:
        frame[column] = pd.array(frame[column], dtype='Int64')
    return frame


def _bounds_for_model(model_rates, max_interval, refined_rows=()):
    """Apply KL inclusion within m and across nested domains on one ring.

    Every certified m-subset family in a larger domain certifies the same or
    smaller number of erasures in a smaller domain. A failure in the smaller
    domain is also a failure in the larger domain. Ring translation symmetry
    lets us use domain length to test inclusion, even for centered windows.
    """
    seed = model_rates.iloc[0]
    N = int(seed.N)
    if not 0 <= max_interval <= N:
        raise ValueError(f'Invalid L_max={max_interval} for N={N}')
    lower_facts = [(N, 0, 'empty erasure')]
    upper_facts = []
    if max_interval:
        lower_facts.append((max_interval, max_interval, 'maximal correctable interval'))
        lower_facts.append((N, 1, 'one site and cyclic translation'))
    if max_interval < N:
        first_failure = max_interval + 1
        upper_facts.append((first_failure, first_failure, 'first failing contiguous interval'))

    for row in model_rates.itertuples(index=False):
        size, m = int(row.subset_domain_size), int(row.erasure_size)
        if not 1 <= m <= size <= N:
            raise ValueError(f'Invalid comparison domain for N={N}, size={size}, m={m}')
        label = f'{row.scope} size {size}'
        proven_lower = getattr(row, 'guaranteed_m_lower_bound', None)
        if pd.notna(proven_lower):
            lower_facts.append((size, int(proven_lower), f'{label}: verified lower bound'))
        witness_size = getattr(row, 'witness_size', None)
        if pd.notna(witness_size):
            if not 1 <= int(witness_size) <= size:
                raise ValueError(f'Invalid witness size {witness_size} in {label}')
            upper_facts.append((size, int(witness_size), f'{label}: verified failure size {int(witness_size)}'))
        if pd.isna(row.all_correctable):
            continue
        if row.all_correctable:
            lower_facts.append((size, m, f'{label}: {row.mode} at m={m}'))
        else:
            upper_facts.append((size, m, f'{label}: failure at m={m}'))

    for item in refined_rows:
        lower_facts.append((int(item.window_size), int(item.m100_lower), 'verified window lower bound'))
        if pd.notna(item.m100_upper) and item.m100_upper < item.window_size:
            upper_facts.append((int(item.window_size), int(item.m100_upper)+1, 'verified window failure bound'))

    records = []
    for (scope, W), domain in model_rates.groupby(_DOMAIN_KEYS, dropna=False, sort=True):
        size = int(domain.subset_domain_size.iloc[0])
        if domain.subset_domain_size.nunique() != 1:
            raise ValueError('Different domain sizes in the same model and scope')
        lower, lower_basis = max(((min(size, k), reason) for domain_size, k, reason in lower_facts
                                  if domain_size >= size), key=lambda item: item[0])
        # A smaller fully correctable region also proves success for every site
        # in itself. For a window shorter than L_max, arbitrary subsets fit.
        upper, upper_basis = min([(size, 'domain size')] +
                                 [(k - 1, reason) for domain_size, k, reason in upper_facts
                                  if domain_size <= size], key=lambda item: item[0])
        if lower > upper:
            raise AssertionError(f'Contradictory KL evidence: N={N}, domain={size}, '
                                 f'[{lower}, {upper}], {lower_basis}, {upper_basis}')
        records.append(dict(pair_id=seed.pair_id, seed_0=seed.seed_0, seed_1=seed.seed_1,
                            inflation_n=int(seed.inflation_n), N=N, scope=scope,
                            window_size=W, subset_domain_size=size, L_max=max_interval,
                            m100_lower=lower, m100_upper=upper,
                            m100_exact=lower if lower == upper else pd.NA,
                            lower_basis=lower_basis, upper_basis=upper_basis))
    return records


def build_thresholds(rates, lmax, refinement=None):
    """Return m100 bounds, N100 on tested N values, and per-point evidence.

    An all-success sample is recorded even if a separate, explicitly tested
    pattern disproves universal correction. The bounds may be tightened by
    certificates/witnesses at other erasure sizes or window widths on the same
    code. No interpolation or monotonicity assumption across N is used.
    """
    if rates.empty:
        return dict(bounds=pd.DataFrame(), thresholds=pd.DataFrame(), evidence=pd.DataFrame())
    indexed_lmax = lmax.set_index(_MODEL_KEYS, verify_integrity=True).L_max
    bound_records = []
    refined = {} if refinement is None else dict(tuple(refinement.groupby(_MODEL_KEYS, sort=False)))
    for model_key, model_rates in rates.groupby(_MODEL_KEYS, sort=True):
        subset = refined.get(model_key)
        rows = () if subset is None else subset.itertuples(index=False)
        bound_records.extend(_bounds_for_model(model_rates, int(indexed_lmax.loc[model_key]), rows))
    bounds = _nullable_integers(pd.DataFrame(bound_records), ['window_size', 'm100_exact'])
    keys = _MODEL_KEYS + _DOMAIN_KEYS
    raw = rates.copy()
    raw['window_size'] = pd.array(raw.window_size, dtype='Int64')
    evidence = raw.merge(bounds[keys + ['m100_lower', 'm100_upper', 'lower_basis', 'upper_basis']],
                         on=keys, how='left', validate='many_to_one')
    evidence['universal_status'] = np.select(
        [evidence.erasure_size <= evidence.m100_lower, evidence.erasure_size > evidence.m100_upper],
        ['certified', 'disproved'], default='unresolved')
    evidence['sampled_all_success'] = (evidence['mode'].eq('sampled') & evidence.trials.gt(0)
                                      & evidence.trials.eq(evidence.successes))

    records = []
    groups = ['pair_id', 'scope', 'window_size', 'erasure_size']
    for key, group in evidence.groupby(groups, dropna=False, sort=True):
        group = group.sort_values(['N', 'inflation_n'])
        cert = group[group.universal_status.eq('certified')]
        sampled = group[group.sampled_all_success]
        unresolved = group[group.universal_status.eq('unresolved')]
        first = cert.iloc[0] if len(cert) else None
        first_sample = sampled.iloc[0] if len(sampled) else None
        earlier = unresolved if first is None else unresolved[unresolved.N < first.N]
        earlier_sizes = list(map(int, earlier.N))
        candidates = earlier_sizes + ([int(first.N)] if first is not None else [])
        if first is not None:
            status = 'earlier_unresolved' if earlier_sizes else 'certified_minimum'
        else:
            status = 'unresolved' if earlier_sizes else 'none_in_grid'
        records.append(dict(zip(groups, key), seed_0=group.seed_0.iloc[0], seed_1=group.seed_1.iloc[0],
                            N_first_certified=int(first.N) if first is not None else pd.NA,
                            n_first_certified=int(first.inflation_n) if first is not None else pd.NA,
                            N_first_sampled_all_success=int(first_sample.N) if first_sample is not None else pd.NA,
                            first_sample_universal_status=first_sample.universal_status if first_sample is not None else pd.NA,
                            N_first_possible=min(candidates) if candidates else pd.NA,
                            unresolved_earlier_N=json.dumps(earlier_sizes),
                            possible_first_N_on_grid=json.dumps(candidates), status=status))
    thresholds = _nullable_integers(pd.DataFrame(records), ['window_size', 'N_first_certified',
                                    'n_first_certified', 'N_first_sampled_all_success', 'N_first_possible'])
    return dict(bounds=bounds, thresholds=thresholds, evidence=evidence)


def plot_comparison(comparison, primary_window=50, *, output_dir=None):
    """One figure per logical pair and erasure size, with fixed-window and ring rates."""
    if comparison.empty:
        return []
    data = comparison[comparison.window_size.eq(primary_window)]
    if data.empty:
        return []
    destination = Path(output_dir) if output_dir is not None else None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
    colors = {'win': '#14686b', 'ring': '#bd4e29'}
    markers = {'exact': 'o', 'full_window_proof': 'o', 'sampled': 'D'}
    figures = []
    for pair_id, pair in data.groupby('pair_id', sort=True):
        tested_sizes = sorted(map(int, pair.N.unique()))
        for m, results in pair.groupby('erasure_size', sort=True):
            results = results.sort_values('N')
            fig, ax = plt.subplots(figsize=(8.4, 4.9), layout='constrained')
            for scope, style in [('win', '-'), ('ring', '--')]:
                color = colors[scope]
                # Use a larger, hollow window marker to keep coincident points visible.
                ax.plot(results.N, results['R_' + scope] * 100, color=color, linestyle=style,
                        linewidth=1.7, zorder=1)
                for mode, g in results.groupby('mode_' + scope):
                    y = g['R_' + scope].to_numpy(float) * 100
                    if mode == 'sampled':
                        low = g['ci95_low_' + scope].to_numpy(float) * 100
                        high = g['ci95_high_' + scope].to_numpy(float) * 100
                        ax.errorbar(g.N, y, yerr=np.maximum(0, [y - low, high - y]),
                                    fmt='none', ecolor=color, capsize=3, lw=1.15, zorder=2)
                    marker = markers[mode]
                    hollow = mode == 'full_window_proof'
                    ax.scatter(g.N, y, s=80 if scope=='win' else 35, marker=marker,
                               facecolors='none' if hollow else color,
                               edgecolors=color, linewidths=1.5, zorder=3 if scope=='win' else 4)
            ax.set(title=f'Window and whole-ring erasures  |  m = {m}', xlabel='Physical qubits N',
                   ylabel='KL correction rate', ylim=(-4, 104))
            if len(tested_sizes) <= 10:
                ax.set_xticks(tested_sizes)
                if len(tested_sizes) > 7:
                    ax.tick_params(axis='x', labelrotation=30)
            ax.set_xlim(min(tested_sizes) - .05 * max(1, np.ptp(tested_sizes)),
                        max(tested_sizes) + .05 * max(1, np.ptp(tested_sizes)))
            ax.set_yticks(range(0, 101, 20))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.grid(axis='y', alpha=.25, linewidth=.7)
            ax.spines[['top', 'right']].set_visible(False)
            legend = [Line2D([], [], color=colors['win'], lw=2, label=f'Fixed window (W = {primary_window})'),
                      Line2D([], [], color=colors['ring'], lw=2, ls='--', label='Whole ring'),
                      Line2D([], [], color='#45545c', lw=0, marker='o', label='Exact enumeration'),
                      Line2D([], [], color='#45545c', lw=0, marker='o', markerfacecolor='none',
                             label='Full-window proof'),
                      Line2D([], [], color='#45545c', lw=0, marker='D', label='Sample with 95% Wilson interval')]
            fig.legend(handles=legend, loc='outside lower center', ncol=3, fontsize=8,
                       frameon=False, columnspacing=1.5)
            if destination:
                filename = f'comparison_{quote(str(pair_id), safe="")}_W{primary_window}_m{int(m)}'
                for ext in ('png', 'svg'):
                    fig.savefig(destination / (filename + '.' + ext), dpi=170, bbox_inches='tight')
            figures.append(fig)
    return figures
