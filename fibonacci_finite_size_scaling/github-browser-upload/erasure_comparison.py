"""Known-location erasures drawn inside a fixed interval or over the entire ring.

Rates are exact fractions or estimates over uniform m-subsets. Constructive
witnesses answer the separate worst-case question without entering random counts.
All quantum outcomes come from the existing LogicalPair.evaluate implementation.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from itertools import islice
from math import comb, isfinite
from pathlib import Path
from time import perf_counter

import pandas as pd

import finite_size_scaling as fs
import recoverability_kl as kl
from theory import L_theory, paper_seed_conditions


DEFAULT_COMPARISON = dict(INFLATION_LIST=list(range(5, 11)), WINDOW_SIZE_LIST=[50],
                          ERASURE_SIZE_LIST=[10, 20, 30, 40, 50])
_IDENTIFIERS = ['pair_id', 'seed_0', 'seed_1', 'inflation_n', 'N']


def _models(config, cache):
    pairs = [dict(pair_id=config['PAIR_ID'], seed_0=config['SEED_0'], seed_1=config['SEED_1']),
             *config['EXTRA_SEED_PAIRS']]
    models = {}
    seen = set()
    for pair in pairs:
        pid, s0, s1 = (pair[k] for k in ('pair_id', 'seed_0', 'seed_1'))
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError('Each seed pair needs a distinct, nonempty pair_id')
        seen.add(pid)
        kl.validate_pair(s0, s1)
        for n in config['INFLATION_LIST']:
            model = cache.get((pid, n))
            if model is None or (model.seed_0, model.seed_1, model.inflation_n) != (s0, s1, n):
                model = kl.LogicalPair(s0, s1, n)
            models[pid, n] = model
    return pairs, models


def _contiguous_limit(model):
    """Nested intervals for binary search; evaluate both sides of the boundary."""
    tested = {}

    def correct(length):
        if length not in tested:
            tested[length] = bool(model.evaluate(range(length))['KL_correctable'])
        return tested[length]

    low, high = 0, 1
    while high < model.N and correct(high):
        low, high = high, min(2 * high, model.N)
    while high - low > 1:
        mid = (high + low) // 2
        if correct(mid):
            low = mid
        else:
            high = mid
    if not correct(low) or correct(high):
        raise AssertionError('Inconsistent maximal correctable interval for a nontrivial code')
    return low, len(tested)


def _failed_subset(model, contiguous_failure):
    """A smaller verified failure, not a claim of minimum distance."""
    witness = list(range(contiguous_failure))
    for site in tuple(witness):
        candidate = [x for x in witness if x != site]
        if not model.evaluate(candidate)['KL_correctable']:
            witness = candidate
    if not witness or model.evaluate(witness)['KL_correctable']:
        raise AssertionError('Failure witness did not reproduce')
    return tuple(witness)


def _first_failing_pair(model):
    # Translation invariance reduces all pairs to their shortest cyclic separation.
    # The first failing separation also rules on all smaller window domains.
    for distance in range(1, model.N // 2 + 1):
        if not model.evaluate((0, distance))['KL_correctable']:
            return distance
    return None


def _witness_info(domain, lmax, minimal, pair_distance):
    if domain <= lmax:
        return (), domain
    if lmax == 0:
        return (0,), 0
    if pair_distance is not None and pair_distance < domain:
        return (0, pair_distance), 1
    return minimal, min(2, domain)


def _plan(config, domain, m):
    return kl.generate_erasure_patterns(domain, m, 'auto', config['MAX_EXACT_PATTERNS'],
                                        config['NUM_RANDOM_SAMPLES'], config['RANDOM_SEED'])


def _pattern_digest(digest, relative):
    # Same serialization as finite_size_scaling._evaluate_patterns.
    digest.update(json.dumps(relative, separators=(',', ':')).encode() + b'\n')


def _run_rate(model, plan, start, proof, witness, guaranteed_min, full_result):
    domain, m = plan.N, plan.m
    first_bad = None
    sample_trials = successes = 0
    digest = hashlib.sha256()
    if m == domain:
        mode, sample_trials, successes = 'exact', 1, int(full_result)
        positions = tuple(range(domain))
        _pattern_digest(digest, positions)
        first_bad = None if full_result else positions
    elif proof:
        mode = 'full_window_proof'
    else:
        mode = 'exact' if plan.mode == 'exact' else 'sampled'
        for relative in plan:
            absolute = tuple(start + r for r in relative)
            passed = model.evaluate(absolute)['KL_correctable']
            sample_trials += 1
            successes += int(passed)
            if not passed and first_bad is None:
                first_bad = relative
            _pattern_digest(digest, relative)

    if mode == 'full_window_proof':
        rate = lo = hi = 1.0
    else:
        rate = successes / sample_trials
        lo, hi = kl.wilson(successes, sample_trials) if mode == 'sampled' else (rate, rate)
        lo, hi = min(lo, rate), max(hi, rate)

    # Include deterministic evidence separately from random successes and CI.
    available_witnesses = [w for w in (witness, first_bad) if w is not None and len(w) > 0]
    smallest = min(available_witnesses, key=len, default=())
    padded = None
    if smallest and len(smallest) <= m:
        missing = (i for i in range(domain) if i not in smallest)
        expanded = tuple(sorted((*smallest, *islice(missing, m - len(smallest)))))
        padded = tuple(start + i for i in expanded)
        if model.evaluate(padded)['KL_correctable']:
            raise AssertionError('KL failure was not inherited by a superset')
    if (proof or mode == 'exact' and successes == sample_trials) and padded is not None:
        raise AssertionError('Certified success contradicts a failure witness')
    if padded is not None:
        all_correctable = False
    elif mode != 'sampled' or m <= guaranteed_min:
        all_correctable = True
    else:
        all_correctable = pd.NA
    absolute_witness = tuple(start + r for r in smallest) if smallest else None
    return dict(mode=mode, rate=rate, population=plan.total_patterns, trials=sample_trials,
                successes=successes, ci95_low=lo, ci95_high=hi, all_correctable=all_correctable,
                guaranteed_m_lower_bound=guaranteed_min,
                sample_all_success=(mode == 'sampled' and successes == sample_trials),
                first_failure_relative=first_bad,
                first_failure_absolute=tuple(start + r for r in first_bad) if first_bad is not None else None,
                witness_size=len(smallest) if smallest else pd.NA,
                witness_relative=smallest or None, witness_absolute=absolute_witness,
                deterministic_failure_absolute=padded,
                pattern_digest=digest.hexdigest() if sample_trials else None)


def _reference_check(windows, reference_dir):
    if reference_dir is None:
        return []
    path = Path(reference_dir) / 'finite_size_windows.csv'
    historical = pd.read_csv(path, dtype={'seed_0': str, 'seed_1': str})
    checks = []
    for row in windows:
        hits = historical[(historical.seed_0 == row['seed_0']) & (historical.seed_1 == row['seed_1'])
                          & (historical.window_size == row['window_size']) & (historical.N == row['N'])
                          & (historical.inflation_n == row['inflation_n'])]
        for old in hits.itertuples():
            match = bool(old.KL_correctable_window) == row['KL_correctable_window']
            if not match:
                raise AssertionError(f'Existing full-window result differs: {row}')
            checks.append(dict(pair_id=row['pair_id'], inflation_n=row['inflation_n'], N=row['N'],
                               window_size=row['window_size'], test='reference_window', matched=match))
    return checks


def _benchmark(config, models, jobs):
    records = []
    for key, model in models.items():
        group = [job for job in jobs if (job['pair_id'], job['inflation_n']) == key]
        timed = [j for j in group if j['m'] != j['domain'] and not j['proof']]
        budget = max(100, min(1000, config['BENCHMARK_PATTERNS']))
        seconds = {}
        for index, job in enumerate(timed):
            ntest = budget // len(timed) + (index < budget % len(timed))
            if not ntest:
                continue
            plan = _plan(config, job['domain'], job['m'])
            begin = perf_counter()
            count = 0
            for relative in islice(plan, ntest):
                model.evaluate(tuple(job['start'] + r for r in relative))
                count += 1
            elapsed = perf_counter() - begin
            seconds[job['domain'], job['m']] = (elapsed / count, elapsed, count)
        max_cost = max((v[0] for v in seconds.values()), default=0.)
        for j in group:
            plan = _plan(config, j['domain'], j['m'])
            singleton = j['m'] == j['domain']
            need = 0 if j['proof'] or singleton else plan.sample_count
            average, elapsed, count = seconds.get((j['domain'], j['m']), (max_cost if need else 0., 0., 0))
            records.append(dict(pair_id=key[0], inflation_n=key[1], N=model.N, scope=j['scope'],
                                subset_domain_size=j['domain'], erasure_size=j['m'],
                                population=plan.total_patterns, planned_direct_trials=need,
                                mode='exact' if singleton else 'full_window_proof' if j['proof']
                                else 'sampled' if plan.mode=='random' else 'exact',
                                benchmark_trials=count, elapsed_seconds=elapsed,
                                seconds_per_pattern=average, estimated_seconds_per_10000=10000*average,
                                estimated_full_seconds=average*need*config['BENCHMARK_SAFETY_FACTOR']))
    return pd.DataFrame(records)


def prepare_comparison(config, model_cache=None, reference_dir=None):
    """Cache models, check contiguous limits, and time a bounded scan before running."""
    begin = perf_counter()
    c = fs._config({**DEFAULT_COMPARISON, **config})
    pairs, models = _models(c, model_cache or {})
    validations = []
    windows, limits, jobs = [], [], []
    small = fs.validate_small(dict(pairs=pairs))
    for pid, group in small.groupby('pair_id'):
        validations.append(dict(pair_id=pid, N=int(group.N.iloc[0]), test='small_exhaustive_legacy',
                                checked_patterns=len(group), matched=bool(group.matched.all())))
    for (pid, n), model in models.items():
        identity = {k:model.metadata[k] for k in _IDENTIFIERS if k!='pair_id'} | {'pair_id':pid}
        eligible = [w for w in c['WINDOW_SIZE_LIST'] if w<=model.N]
        if len(eligible) != len(c['WINDOW_SIZE_LIST']):
            warnings.warn(f'{pid}, n={n}: skipping windows larger than N={model.N}', RuntimeWarning)
        if not eligible:
            continue
        lmax, limit_trials = _contiguous_limit(model)
        minimal = _failed_subset(model, lmax+1)
        pair_distance = _first_failing_pair(model) if lmax else None
        theory = L_theory(n)
        applicable = n >= 1 and paper_seed_conditions(model.seed_0, model.seed_1)['paper_seed_condition']
        if applicable and min(model.N, theory) > lmax:
            raise AssertionError('Numerical L_max contradicts the applicable theoretical guarantee')
        ring_witness, ring_min = _witness_info(model.N, lmax, minimal, pair_distance)
        limits.append(dict(identity, L_max=lmax, first_failing_length=lmax+1, L_theory=theory,
                           theory_guarantee_applicable=applicable, bisection_trials=limit_trials,
                           ring_witness_size=len(ring_witness), ring_witness_absolute=ring_witness,
                           contiguous_failure_witness_relative=minimal,
                           ring_guaranteed_m_lower_bound=ring_min))
        ms = [m for m in c['ERASURE_SIZE_LIST'] if any(m<=w for w in eligible)]
        for m in ms:
            jobs.append(dict(identity, scope='ring', domain=model.N, m=m, start=0, proof=False,
                             witness=ring_witness, guaranteed_min=ring_min, full_result=False))
        for w in eligible:
            start = (model.N - w)//2
            full = tuple(range(start, start+w))
            checked = model.evaluate(full)
            full_ok = bool(checked['KL_correctable'])
            if full_ok != (w<=lmax):
                raise AssertionError(f'Window vs. L_max mismatch: {pid}, N={model.N}, W={w}')
            shape = tuple(sorted({0,w//2,w-1}))
            for rel in (tuple(range(w)), shape):
                base = model.evaluate(tuple(start+i for i in rel))
                moved = model.evaluate(tuple((model.N-1+i)%model.N for i in rel))
                matched = all(base[k]==moved[k] for k in ('KL_diagonal','KL_offdiagonal','KL_correctable','recoverable_both'))
                if not matched:
                    raise AssertionError('Cyclic translation changed a KL outcome')
            witness, guaranteed_min = _witness_info(w,lmax,minimal,pair_distance)
            if witness and model.evaluate(tuple(start+i for i in witness))['KL_correctable']:
                raise AssertionError('Translated failure witness did not reproduce')
            windows.append(dict(identity,window_size=w,window_start=start,window_end=start+w-1,
                                KL_correctable_window=full_ok,L_max=lmax,L_theory=theory,
                                theory_window_guaranteed=applicable and w<=theory,
                                window_witness_size=len(witness) if witness else pd.NA,
                                window_witness_relative=witness or None,
                                window_witness_absolute=tuple(start+i for i in witness) if witness else None,
                                guaranteed_m_lower_bound=guaranteed_min))
            validations.append(dict(identity,window_size=w,test='wrap_translation_and_L_max',matched=True))
            for m in ms:
                # When W=N, the two probability spaces and random streams coincide.
                if m<=w and w!=model.N:
                    jobs.append(dict(identity,scope='win',domain=w,m=m,start=start,proof=full_ok,
                                     witness=witness,guaranteed_min=guaranteed_min,full_result=full_ok))
    if not jobs:
        raise ValueError('No eligible (N, W, m) satisfies 1 <= m <= W <= N')
    validations.extend(_reference_check(windows, reference_dir))
    bench = _benchmark(c, models, jobs)
    estimate = float(bench.estimated_full_seconds.sum())
    if estimate > c['MAX_ESTIMATED_SECONDS']:
        warnings.warn(f'Comparison estimate {estimate:.0f}s exceeds time limit {c["MAX_ESTIMATED_SECONDS"]}s', RuntimeWarning)
    return dict(config=c,config_fingerprint=fs._fingerprint(c),models=models,windows=pd.DataFrame(windows),
                lmax=pd.DataFrame(limits),validation=pd.DataFrame(validations),jobs=jobs,benchmark=bench,
                size_table=pd.DataFrame([dict(model.metadata,pair_id=pid) for (pid,n),model in models.items()]),
                reference_dir=str(reference_dir) if reference_dir is not None else None,
                preflight_seconds=perf_counter()-begin)


def run_comparison(prepared, *, run_full=None, max_estimated_seconds=None, progress=None):
    """Return raw scoped rates and one window/ring comparison per comparable cell."""
    c = prepared['config']
    enabled = c['RUN_FULL_ANALYSIS'] if run_full is None else run_full
    if enabled is not True:
        raise RuntimeError('Enable comparison execution after reviewing the benchmark')
    if fs._fingerprint(c)!=prepared['config_fingerprint'] or not prepared['validation'].matched.all():
        raise RuntimeError('Comparison configuration or validation changed; run preflight again')
    estimate = float(prepared['benchmark'].estimated_full_seconds.sum())
    limit = c['MAX_ESTIMATED_SECONDS'] if max_estimated_seconds is None else max_estimated_seconds
    if isinstance(limit,bool) or not isinstance(limit,(float,int)) or not isfinite(limit) or limit<=0:
        raise ValueError('Time limit must be a finite positive number')
    if not isfinite(estimate) or estimate>limit:
        raise RuntimeError(f'Estimated {estimate:.1f}s exceeds time limit {limit:.1f}s; review the benchmark')
    begin = perf_counter()
    records, by_key = [], {}
    for j in prepared['jobs']:
        pid,n,domain,m = j['pair_id'],j['inflation_n'],j['domain'],j['m']
        plan = _plan(c,domain,m)
        model = prepared['models'][pid,n]
        metrics = _run_rate(model,plan,j['start'],j['proof'],j['witness'],j['guaranteed_min'],j['full_result'])
        identity = {k:j[k] for k in _IDENTIFIERS}
        record = dict(identity,scope=j['scope'],subset_domain_size=domain,erasure_size=m,
                      window_size=domain if j['scope']=='win' else pd.NA,
                      absolute_start=j['start'],random_seed=plan.random_seed,**metrics)
        records.append(record)
        by_key[pid,n,domain,m] = record
        if progress:
            progress(f'{pid}  N={model.N}  {j["scope"]} ({domain})  m={m}  {metrics["mode"]}  {metrics["rate"]:.4f}')
    comparisons = []
    for w in prepared['windows'].to_dict('records'):
        for m in c['ERASURE_SIZE_LIST']:
            if m>w['window_size']:
                continue
            cell = dict(w, erasure_size=m)
            for scope, domain in [('win', w['window_size']), ('ring',w['N'])]:
                record = by_key[w['pair_id'],w['inflation_n'],domain,m]
                if scope=='win' and domain==w['N']:
                    records.append(dict(record,scope='win',window_size=domain))
                cell['R_'+scope] = record['rate']
                for k in ('mode','population','trials','successes','ci95_low','ci95_high','all_correctable',
                          'first_failure_relative','first_failure_absolute','witness_size','witness_relative',
                          'witness_absolute','deterministic_failure_absolute','sample_all_success','pattern_digest',
                          'guaranteed_m_lower_bound'):
                    cell[k+'_'+scope] = record[k]
            cell['delta_R'] = cell['R_win']-cell['R_ring']
            comparisons.append(cell)
    return dict(rates=pd.DataFrame(records),comparison=pd.DataFrame(comparisons),
                **{k:prepared[k] for k in ['windows','lmax','validation','benchmark','size_table']},
                metadata=dict(config=c,estimated_seconds=estimate,preflight_seconds=prepared['preflight_seconds'],
                              elapsed_seconds=perf_counter()-begin,config_fingerprint=prepared['config_fingerprint'],
                              distinct_scope_jobs=len(prepared['jobs']),reference_dir=prepared['reference_dir'],
                              sampling='IID uniform m-subsets with replacement across trials; seed:domain:m',
                              evidence='Failure witnesses evaluated separately and excluded from trial counts',
                              source_sha256={Path(p).name:fs._sha(p) for p in (__file__,kl.__file__,kl.legacy.__file__)}))
