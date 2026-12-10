"""Exact and uniformly sampled KL erasure rates for windows on Fibonacci rings."""

from __future__ import annotations

import hashlib
import json
from itertools import islice
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from erasure_comparison import _contiguous_limit, _failed_subset, _pattern_digest
import recoverability_kl as kl
from width_bounds import certify_capacity


WIDTHS = tuple(range(20, 101, 10))
ERASURES = (1, 2, 5, *range(10, 101, 10))
DEPTHS = tuple(range(5, 11))
SEEDS = ('000111', '010101')


def _bits(sites):
    return sum(1 << i for i in sites)


def _disjoint_translates(width, shapes):
    """Choose a reproducible lower bound on the number of disjoint obstructions."""
    occupied = set()
    chosen = []
    for shape in shapes:
        for offset in range(width - max(shape)):
            shifted = tuple(offset + i for i in shape)
            if occupied.isdisjoint(shifted):
                chosen.append(shifted)
                occupied.update(shifted)
    return chosen


def _record_window(model, width, lmax, shape, pair_ok, lower):
    full_ok = bool(model.evaluate(range(width))['KL_correctable'])
    if full_ok != (width <= lmax):
        raise AssertionError('Window fails the verified contiguous-length test')
    failed_d = [d for d in range(1, width) if not pair_ok[min(d, model.N - d)]]
    shapes = [(0, d) for d in failed_d]
    if shape[-1] < width and shape not in shapes:
        shapes.append(shape)
    shapes.sort(key=lambda s: (len(s), s[-1]))
    pack = _disjoint_translates(width, shapes)
    if shapes and (full_ok or len(shapes[0]) <= lower):
        raise AssertionError('Failure contradicts a certified capacity')
    return dict(N=model.N, W=width, L_max=lmax, whole_window_KL=full_ok,
                certified_m_lower=lower, failing_pair_separations=failed_d,
                failed_shapes=shapes, disjoint_failed_sets=pack)


def _first_witness(shapes, m):
    return next((s for s in shapes if len(s) <= m), ())


def _padded_failure(model, width, m, witness):
    if not witness:
        return None
    missing = (i for i in range(width) if i not in witness)
    expanded = tuple(sorted((*witness, *islice(missing, m-len(witness)))))
    if model.evaluate(expanded)['KL_correctable']:
        raise AssertionError('Padding a verified failure changed its KL outcome')
    return expanded


def _proof_result(method, successes, total):
    return dict(method=method, trials=0, successes=None, exact_successes=successes,
                rate=successes/total, direct_trial_kl_calls=0, first_failure_relative=None,
                pattern_digest=None)


def _classify_patterns(model, plan, window):
    # Every translated failure remains a failure in all supersets. An interval
    # of at most L_max sites has correctable subsets at every translation.
    distances = window['failing_pair_separations']
    other_shapes = [s for s in window['failed_shapes'] if len(s) != 2 and len(s) <= plan.m]
    lmax = window['L_max']
    successes = direct = 0
    first_bad = None
    digest = hashlib.sha256()
    for sites in plan:
        _pattern_digest(digest, sites)
        if sites[-1] - sites[0] < lmax:
            passed = True
        else:
            mask = _bits(sites)
            failed = any(mask & (mask >> d) for d in distances)
            if not failed:
                for shape in other_shapes:
                    anchors = mask
                    for delta in shape[1:]:
                        anchors &= mask >> delta
                    if anchors:
                        failed = True
                        break
            if failed:
                passed = False
            else:
                direct += 1
                passed = bool(model.evaluate(sites)['KL_correctable'])
        successes += passed
        if not passed and first_bad is None:
            first_bad = sites
    exact = plan.mode == 'exact'
    return dict(method='exact' if exact else 'sampled', trials=plan.sample_count,
                successes=successes, exact_successes=successes if exact else None,
                rate=successes/plan.sample_count, direct_trial_kl_calls=direct,
                first_failure_relative=first_bad, pattern_digest=digest.hexdigest())


def _cell(model, window, m, samples, exact_limit, seed):
    width = window['W']
    total = comb(width, m)
    witness = _first_witness(window['failed_shapes'], m)
    if window['whole_window_KL']:
        result = _proof_result('whole_window', total, total)
    elif m == width:
        result = _proof_result('whole_window_failure', 0, total)
    elif m <= window['certified_m_lower']:
        result = _proof_result('guaranteed_subsets', total, total)
    elif m == 2:
        bad = sum(width-d for d in window['failing_pair_separations'])
        result = _proof_result('pair_distances', total-bad, total)
    elif len(window['disjoint_failed_sets']) > width-m:
        result = _proof_result('disjoint_failures', 0, total)
    else:
        plan = kl.generate_erasure_patterns(width, m, 'auto', exact_limit, samples, seed)
        result = _classify_patterns(model, plan, window)
    exact = result['method'] != 'sampled'
    rate = result['rate']
    ci = (rate, rate) if exact else kl.wilson(result['successes'], result['trials'])
    if not witness:
        witness = result['first_failure_relative']
    if exact and rate == 1 and witness:
        raise AssertionError('Verified failure contradicts all-configuration success')
    example = _padded_failure(model, width, m, witness)
    return dict(N=model.N, inflation_n=model.inflation_n, W=width, m=m,
                population=total, **result, ci95_low=min(ci[0],rate), ci95_high=max(ci[1],rate),
                is_exact=exact, witness_relative=witness or None, failure_example_relative=example,
                evidence_id=f'N{model.N}_W{width}', random_seed=seed if not exact else None)


def _integers(values, name, minimum):
    values = sorted({kl.require_int(v, name, minimum) for v in values})
    if not values:
        raise ValueError(f'{name} must be nonempty')
    return values


def run_width_rates(output_dir, *, widths=WIDTHS, erasures=ERASURES, depths=DEPTHS,
                    samples=10000, exact_limit=100000, random_seed=42, bounds_file=None,
                    progress=None):
    """Write rate and certificate tables; coordinates are relative to a fixed window.

    Bounds above the whole-window and one-site guarantees are re-certified
    against the actual model before using them to claim a population rate.
    """
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    widths = _integers(widths, 'widths', 1)
    erasures = _integers(erasures, 'erasures', 1)
    depths = _integers(depths, 'depths', 0)
    samples = kl.require_int(samples, 'samples', 1)
    exact_limit = kl.require_int(exact_limit, 'exact_limit', 1)
    random_seed = kl.require_int(random_seed, 'random_seed')
    bound_rows = {}
    if bounds_file is not None:
        bounds_path = Path(bounds_file)
        bounds = pd.read_csv(bounds_path)
        bound_rows = bounds.set_index(['N','W'], verify_integrity=True).m100_lower.to_dict()

    records, evidence = [], {}
    for n in depths:
        model = kl.LogicalPair(*SEEDS, n)
        eligible = [w for w in widths if w <= model.N]
        if not eligible:
            continue
        lmax, _ = _contiguous_limit(model)
        failed_shape = _failed_subset(model, lmax+1)
        max_sep = min(max(eligible)-1, model.N//2)
        pair_ok = {d: bool(model.evaluate((0,d))['KL_correctable'])
                   for d in range(1, max_sep+1)}
        plateau = None
        for width in eligible:
            simple_lower = width if width <= lmax else int(lmax >= 1)
            lower = max(simple_lower, int(bound_rows.get((model.N,width), 0)))
            if not 0 <= lower <= width:
                raise ValueError(f'Invalid guaranteed bound for N={model.N}, W={width}')
            if lower > simple_lower:
                if plateau is None:
                    failed_distance = next(d for d in range(1, model.N // 2 + 1)
                                           if not model.evaluate((0, d))['KL_correctable'])
                    plateau = certify_capacity(model, lmax, failed_shape, failed_distance)
                if width > plateau['d2'] or lower > plateau['intermediate_m100']:
                    raise ValueError(f'Uncertified bound for N={model.N}, W={width}')
            window = _record_window(model, width, lmax, failed_shape, pair_ok, lower)
            evidence[f'N{model.N}_W{width}'] = window
            for m in sorted({v for v in erasures if v <= width} | {width}):
                records.append(_cell(model, window, m, samples, exact_limit, random_seed))
            if progress is not None:
                progress(f'N={model.N}, W={width} completed')
    if not records:
        raise ValueError('No valid (N, W, m) in the requested grid')
    frame = pd.DataFrame(records, dtype=object)
    for col in ('first_failure_relative','witness_relative','failure_example_relative'):
        frame[col] = frame[col].map(lambda x: json.dumps(x) if x is not None else None)
    meta = dict(seed_0=SEEDS[0], seed_1=SEEDS[1], depths=depths, widths=widths,
                erasures=erasures, always_include_full_window=True,
                samples_per_estimate=samples, exact_limit=exact_limit, random_seed=random_seed,
                pattern_stream='uniform independent m-subsets with replacement across trials; Random(seed:W:m)',
                evidence_coordinates='zero-based window relative positions, window starts at 0 on ring',
                trial_counts='proof rows use 0 trials and blank successes; exact_successes counts population',
                direct_trial_kl_calls='remaining patterns sent to LogicalPair.evaluate after exact inclusion shortcuts',
                bounds_sha256=(hashlib.sha256(bounds_path.read_bytes()).hexdigest()
                               if bounds_file is not None else None),
                method_counts=frame.method.value_counts().to_dict(),
                number_of_valid_cells=len(frame))
    with TemporaryDirectory(dir=dest) as temporary:
        stage = Path(temporary)
        frame.to_csv(stage/'rates.csv', index=False)
        (stage/'rate_evidence.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
        (stage/'rate_metadata.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
        for name in ('rates.csv', 'rate_evidence.json', 'rate_metadata.json'):
            (stage/name).replace(dest/name)
    return frame
