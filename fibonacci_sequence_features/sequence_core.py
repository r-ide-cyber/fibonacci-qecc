"""Translation-invariant classical features of finite Fibonacci orbit codes.

No KL, partial trace, collision geometry, or entropy calculations occur here.
All shifts have equal multiplicity, so averaging N shifts equals averaging the
distinct cyclic orbit, including periodic words.
"""
from collections import Counter
from itertools import combinations, islice
from math import comb
from time import perf_counter
import json
import warnings
import numpy as np
import pandas as pd


def integer(x, name, minimum=0):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(x)


def bitstring(x):
    if not isinstance(x, str) or not x or set(x) - {'0', '1'}:
        raise ValueError('A nonempty binary string is required; preserve leading zeros.')
    return x


def canonical_rotation(x):
    bitstring(x)
    return min(x[i:] + x[:i] for i in range(len(x)))


def pair_identity(a, b):
    return '__'.join(sorted((canonical_rotation(a), canonical_rotation(b))))


def adjacent_classes(x):
    out = set()
    for i in range(len(x)):
        j = (i + 1) % len(x)
        if x[i] != x[j]:
            y = list(x); y[i], y[j] = y[j], y[i]
            out.add(canonical_rotation(''.join(y)))
    return out


def validate_pair(a, b):
    bitstring(a); bitstring(b)
    ca, cb = canonical_rotation(a), canonical_rotation(b)
    if len(a) != len(b) or a.count('1') != b.count('1') or ca == cb:
        raise ValueError('Pair must have equal composition and distinct cyclic classes.')
    sa, sb = adjacent_classes(a), adjacent_classes(b)
    if cb in sa or ca in sb:
        raise ValueError('A periodic single adjacent swap connects the two classes.')
    return dict(seed_length=len(a), k0=a.count('0'), k1=a.count('1'),
                adjacent_swap_valid=True, paper_no_self_swap_0=ca not in sa,
                paper_no_self_swap_1=cb not in sb)


def select_pairs(config):
    mode = config['PAIR_MODE']
    length, k0, k1 = (integer(config[k], k) for k in ('SEED_LENGTH', 'K0', 'K1'))
    if length < 1 or k0 + k1 != length:
        raise ValueError('SEED_LENGTH must equal K0+K1.')
    if mode == 'auto':
        if comb(length, k1) > config.get('MAX_SEED_CANDIDATES', 200000):
            raise ValueError('Seed enumeration budget exceeded; reduce SEED_LENGTH or use manual mode.')
        reps = set()
        for sites in combinations(range(length), k1):
            s = ['0'] * length
            for i in sites: s[i] = '1'
            reps.add(canonical_rotation(''.join(s)))
        if comb(len(reps), 2) > config.get('MAX_PAIR_CANDIDATES', 200000):
            raise ValueError('Pair enumeration budget exceeded.')
        candidates = combinations(sorted(reps), 2)
    elif mode == 'manual':
        candidates = config['MANUAL_PAIRS']
    else:
        raise ValueError('PAIR_MODE must be auto or manual.')
    out = {}; rejected_self = 0
    for a, b in candidates:
        try:
            info = validate_pair(a, b)
            if (len(a), a.count('0'), a.count('1')) != (length, k0, k1):
                raise ValueError('Manual pair composition differs from SEED_LENGTH/K0/K1.')
            # Paper E.1 prohibits a swapped word remaining anywhere in the set,
            # including its original cyclic class. Legacy cross-pair check above
            # is retained and both self flags remain visible for auditing.
            if not (info['paper_no_self_swap_0'] and info['paper_no_self_swap_1']):
                rejected_self += 1
                raise ValueError('A swap returns to the same cyclic class (paper E.1).')
        except ValueError:
            if mode == 'manual': raise
            continue
        a, b = sorted((canonical_rotation(a), canonical_rotation(b)))
        pid = pair_identity(a, b)
        out[pid] = dict(pair_id=pid, seed_0=a, seed_1=b, **info)
    if not out: raise ValueError('No valid logical pairs for this composition.')
    frame = pd.DataFrame(out.values())
    frame.insert(0,'pair_number',range(1,len(frame)+1))
    if len(frame) < 3:
        warnings.warn(f'Only {len(frame)} valid pair(s): across-pair correlation cannot be estimated reliably. Try length 8, K0=K1=4 separately.')
    return frame


def inflate(seed, n, max_n=2000000):
    x = bitstring(seed)
    for _ in range(integer(n, 'inflation_n')):
        if len(x) + x.count('1') > max_n: raise ValueError('Inflated length budget exceeded.')
        x = ''.join('1' if b == '0' else '10' for b in x)
    return x


def unique_orbit_size(x):
    bitstring(x)
    return (x + x).find(x, 1)


def spins(x):
    return 2 * np.frombuffer(bitstring(x).encode(), dtype=np.uint8).astype(np.int16) - 97


def correlation(x, offsets):
    s = spins(x) if isinstance(x, str) else np.asarray(x)
    value = np.ones(len(s), dtype=np.int8)
    for d in offsets: value *= np.roll(s, -int(d)).astype(np.int8)
    return float(value.mean())


def checked_sites(E, N):
    sites = tuple(integer(i, 'site') for i in E)
    if len(set(sites)) != len(sites) or any(i >= N for i in sites):
        raise ValueError('Sites must be distinct integers in [0,N).')
    return tuple(sorted(sites))


def relative_positions(E, N):
    sites = checked_sites(E, N)
    return tuple(i - sites[0] for i in sites) if sites else ()


def pattern_distribution(x, E):
    E = checked_sites(E, len(x))
    if not E: return {'': 1.0}
    # Python integers do not overflow at pattern length > 64.
    codes = [0] * len(x)
    for d in E:
        for i in range(len(x)): codes[i] = (codes[i] << 1) | int(x[(i + d) % len(x)])
    return {format(k, f'0{len(E)}b'): v / len(x) for k, v in Counter(codes).items()}


def tv(p, q):
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in p.keys() | q.keys())


def pattern_mismatch(x, y, E):
    if len(x) != len(y): raise ValueError('Unequal lengths.')
    return tv(pattern_distribution(x, E), pattern_distribution(y, E))


def substring_distribution(x, L):
    L = integer(L, 'substring length', 1)
    if L > len(x): raise ValueError('Substring length exceeds N.')
    extended = x + x[:L - 1]
    # Rolling integer encoding, one cyclic start per site.
    value = int(extended[:L], 2); mask = (1 << L) - 1; counts = Counter({value: 1})
    for i in range(1, len(x)):
        value = ((value << 1) & mask) | int(extended[i + L - 1]); counts[value] += 1
    return {format(k, f'0{L}b'): v / len(x) for k, v in counts.items()}


def run_distribution(x, bit):
    bitstring(x)
    if bit not in x: return {}
    if len(set(x)) == 1: return {len(x): 1.0}
    start = next(i for i in range(len(x)) if x[i] != x[i - 1])
    rotated = x[start:] + x[:start]; counts = Counter(); i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and rotated[j] == rotated[i]: j += 1
        if rotated[i] == bit: counts[j - i] += 1
        i = j
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def structure_factor(x):
    return np.abs(np.fft.fft(spins(x))) ** 2 / len(x)


def max_ring_distance(offsets, N):
    return max((min(abs(a - b), N - abs(a - b)) for a, b in combinations(offsets, 2)), default=0)


def aggregates(values, name, long_flags=None):
    v = np.asarray(values, dtype=float)
    result = {f'{op}_{name}': float(fn(v)) if len(v) else np.nan
              for op, fn in [('mean', np.mean), ('max', np.max), ('sum', np.sum)]}
    if long_flags is not None:
        flag = np.asarray(long_flags, dtype=bool)
        for prefix, selected in [('long_range', v[flag]), ('short_range', v[~flag])]:
            result[f'{prefix}_{name}'] = float(selected.mean()) if len(selected) else np.nan
    return result


def benchmark(pairs, config):
    rows = []
    for n in config['INFLATION_LIST']:
        x = inflate(pairs.iloc[0].seed_0, n, config.get('MAX_N', 2000000)); N = len(x)
        dmax = min(integer(config['MAX_THREE_POINT_DISTANCE'], 'C3 distance'), N - 1)
        qmax = integer(config['MAX_CORRELATION_ORDER'], 'order', 2)
        for order in range(3, qmax + 1):
            d = dmax if order == 3 else min(config.get('MAX_HIGHER_POINT_DISTANCE', dmax), N - 1)
            population = comb(d, order - 1) if d >= order - 1 else 0
            count = population if order == 3 else min(population, config.get('HIGHER_ORDER_SAMPLES', 300))
            sample = list(islice(combinations(range(1, d + 1), order - 1), min(count, 12)))
            t = perf_counter()
            for offsets in sample: correlation(x, (0, *offsets))
            elapsed = perf_counter() - t
            estimate = elapsed / max(1, len(sample)) * count * 2 * len(pairs)
            ops = count * N * order * 2 * len(pairs)
            allowed = estimate <= config.get('MAX_TOTAL_SECONDS', 120) and ops <= config.get('MAX_CORRELATION_OPERATIONS', 100000000)
            rows.append(dict(inflation_n=n, N=N, order=order, max_distance=d, population=population,
                             evaluated_shapes=count, logical_pair_count=len(pairs), benchmark_shapes=len(sample),
                             runtime_seconds=elapsed, estimated_total_seconds=estimate, operations=ops, execute=allowed))
    return pd.DataFrame(rows)


def build_features(pairs, config, plan=None):
    plan = benchmark(pairs, config) if plan is None else plan
    names = ['summary', 'C2', 'C3', 'substrings', 'higher', 'structure', 'runs', 'sizes']
    rows = {name: [] for name in names}; inflated = {}
    long_min = integer(config['LONG_RANGE_DISTANCE_MIN'], 'long range minimum', 1)
    lengths = sorted(set(integer(L, 'substring length', 1) for L in config['SUBSTRING_LENGTH_LIST']))
    for p in pairs.to_dict('records'):
        for n in config['INFLATION_LIST']:
            x, y = (inflate(p[k], n, config.get('MAX_N', 2000000)) for k in ('seed_0', 'seed_1'))
            N = len(x)
            if len(y) != N or y in (x + x): raise ValueError('Inflated logical supports overlap or lengths differ.')
            inflated[p['pair_id'], n] = (x, y)
            key = {k: p[k] for k in ('pair_id', 'seed_0', 'seed_1', 'seed_length', 'k0', 'k1')}
            key.update(inflation_n=n, N=N)
            row = dict(key, p1_0=x.count('1') / N, p1_1=y.count('1') / N,
                       orbit_size_0=unique_orbit_size(x), orbit_size_1=unique_orbit_size(y))
            row.update(p0_0=1-row['p1_0'], p0_1=1-row['p1_1'], density_difference=abs(row['p1_0']-row['p1_1']))
            rows['sizes'].append(dict(key, orbit_size_0=row['orbit_size_0'], orbit_size_1=row['orbit_size_1']))
            run_tv = []
            for bit in '01':
                a, b = run_distribution(x, bit), run_distribution(y, bit); run_tv.append(tv(a, b))
                for L in sorted(a.keys() | b.keys()):
                    rows['runs'].append(dict(key, bit=bit, run_length=L, frequency_0=a.get(L,0), frequency_1=b.get(L,0)))
            row['mean_run_length_difference'] = float(np.mean(run_tv))
            for L in lengths:
                if L > N: row[f'Delta_substring_{L}'] = np.nan; continue
                a,b = substring_distribution(x,L), substring_distribution(y,L)
                row[f'Delta_substring_{L}'] = tv(a,b)
                patterns = [format(i,f'0{L}b') for i in range(2**L)] if L <= 10 else sorted(a.keys() | b.keys())
                for z in patterns:
                    rows['substrings'].append(dict(key, substring_length=L, pattern=z, frequency_0=a.get(z,0), frequency_1=b.get(z,0), frequency_difference=abs(a.get(z,0)-b.get(z,0))))
            row['mean_Delta_substring'] = float(np.nanmean([row[f'Delta_substring_{L}'] for L in lengths])) if any(L <= N for L in lengths) else np.nan
            s0,s1 = spins(x), spins(y); differences=[]; flags=[]
            for d in range(1, min(config['MAX_TWO_POINT_DISTANCE'], N//2)+1):
                a,b = correlation(s0,(0,d)),correlation(s1,(0,d)); delta=abs(a-b)
                differences.append(delta);flags.append(d>=long_min)
                rows['C2'].append(dict(key,distance_d=d,C2_0=a,C2_1=b,Delta_C2=delta,long_range=d>=long_min))
            row.update(aggregates(differences,'Delta_C2',flags));row['n_C2_distances']=len(differences)
            row['range_contrast_C2'] = row['long_range_Delta_C2']-row['short_range_Delta_C2']
            for order in range(3, config['MAX_CORRELATION_ORDER']+1):
                entry=plan[(plan.inflation_n==n)&(plan.order==order)].iloc[0]
                d=int(entry.max_distance); count=int(entry.evaluated_shapes); population=int(entry.population)
                differences=[]; flags=[]
                if bool(entry.execute):
                    if count==population: shapes=combinations(range(1,d+1),order-1)
                    else:
                        rng=np.random.default_rng(config.get('RANDOM_SEED',42)+1009*n+order)
                        selected=set()
                        while len(selected)<count: selected.add(tuple(sorted(rng.choice(np.arange(1,d+1),order-1,replace=False).tolist())))
                        shapes=sorted(selected)
                    for offsets in shapes:
                        a,b=correlation(s0,(0,*offsets)),correlation(s1,(0,*offsets));delta=abs(a-b)
                        is_long=max_ring_distance((0,*offsets),N)>=long_min
                        differences.append(delta);flags.append(is_long)
                        detail=dict(key,order=order,offsets=json.dumps([0,*offsets]),long_range=is_long,estimator='exact' if count==population else 'sampled_shapes')
                        if order==3:
                            detail.update(d1=offsets[0],d2=offsets[1],C3_0=a,C3_1=b,Delta_C3=delta);rows['C3'].append(detail)
                        else:
                            detail.update(Cq_0=a,Cq_1=b,Delta_Cq=delta);rows['higher'].append(detail)
                else: warnings.warn(f'Skipped order {order}, n={n}: benchmark budget exceeded.')
                row.update(aggregates(differences,f'Delta_C{order}',flags))
                row[f'C{order}_status']='exact' if entry.execute and count==population else ('sampled_shapes' if entry.execute else 'budget_skipped')
                row[f'n_C{order}_shapes']=len(differences)
            if config['MAX_CORRELATION_ORDER']<3: row.update(aggregates([],'Delta_C3',[]))
            a,b=structure_factor(x),structure_factor(y);delta=np.abs(a-b)
            row.update(aggregates(delta,'Delta_S'))
            for q in range(N):rows['structure'].append(dict(key,q=q,k=2*np.pi*q/N,S_0=a[q],S_1=b[q],Delta_S=delta[q]))
            # Descriptive bounded score, predeclared weights; never a fitted predictor.
            components=[row['mean_Delta_substring'],row['long_range_Delta_C2']/2,row['mean_Delta_C3']/2]
            row['aggregate_feature_score']=float(np.mean(components)) if np.isfinite(components).all() else np.nan
            rows['summary'].append(row)
    out={k:pd.DataFrame(v) for k,v in rows.items()};out.update(benchmark=plan,inflated=inflated)
    return out
