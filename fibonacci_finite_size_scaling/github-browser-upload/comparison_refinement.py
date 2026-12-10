"""Certify a window's worst-case capacity by checking translation representatives."""
from itertools import combinations
from math import comb
from time import perf_counter

import pandas as pd
from recoverability_kl import require_int


def refinement_plan(prepared, max_checks):
    """Upper bound the number and duration of extra checks per window."""
    limit = require_int(max_checks, 'COMPARISON_REFINE_LIMIT', 0)
    bench = prepared['benchmark']
    rows = []
    for w in prepared['windows'].itertuples(index=False):
        lower = int(w.guaranteed_m_lower_bound)
        upper = w.window_size if pd.isna(w.window_witness_size) else int(w.window_witness_size) - 1
        possible = sum(comb(w.window_size-1, m-1) for m in range(lower+1, upper+1))
        max_probes = min(limit, possible)
        model_times = bench.loc[(bench.pair_id == w.pair_id) & (bench.inflation_n == w.inflation_n), 'seconds_per_pattern']
        seconds = max_probes * model_times.max() * prepared['config']['BENCHMARK_SAFETY_FACTOR'] if max_probes else 0.
        rows.append(dict(pair_id=w.pair_id, inflation_n=w.inflation_n, N=w.N, window_size=w.window_size,
                         initial_lower=lower, initial_upper=upper, max_probes=max_probes, estimated_seconds=seconds))
    return pd.DataFrame(rows)


def refine_window_bounds(prepared, plan):
    """For any nonempty E in a window, E-min(E) is a representative containing site 0.

    If every anchored shape of cardinality k succeeds, inclusion certifies all m<=k.
    A single failed shape gives an upper bound k-1. The configurable cap bounds cost.
    """
    records = []
    for row in plan.itertuples(index=False):
        lower, upper = row.initial_lower, row.initial_upper
        used = 0
        certificate_size = None
        failure = None
        model = prepared['models'][row.pair_id, row.inflation_n]
        begin = perf_counter()
        while lower < upper:
            sizes = [m for m in range(lower+1, upper+1) if comb(row.window_size-1, m-1) <= row.max_probes-used]
            if not sizes:
                break
            m = max(sizes)
            for tail in combinations(range(1, row.window_size), m-1):
                shape = (0, *tail)
                used += 1
                if not model.evaluate(shape)['KL_correctable']:
                    failure = shape
                    upper = m-1
                    break
            else:
                lower = certificate_size = m
        records.append(dict(row._asdict(), m100_lower=lower, m100_upper=upper,
                            certified_size_by_shapes=certificate_size,
                            failed_shape_relative=failure, shapes_checked=used,
                            elapsed_seconds=perf_counter()-begin))
    return pd.DataFrame(records)
