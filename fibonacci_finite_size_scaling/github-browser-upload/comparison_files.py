"""Portable CSV snapshots for the comparison notebook, checked before redisplay."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


_TABLES = ('rates', 'comparison', 'lmax', 'windows', 'benchmark', 'validation',
           'size_table', 'refinement', 'bounds', 'thresholds', 'evidence')
_SOURCES = ('erasure_comparison.py', 'comparison_reporting.py', 'comparison_refinement.py',
            'finite_size_scaling.py', 'recoverability_kl.py', 'legacy_functions.py', 'theory.py')


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: _digest(root / name) for name in _SOURCES}


def snapshot_key(prepared, refine_limit):
    value = f"{prepared['config_fingerprint']}:{refine_limit}"
    return sha256(value.encode()).hexdigest()


def save_tables(result, directory, key):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        hashes = {}
        for name in _TABLES:
            table = result[name].copy()
            for column in table.select_dtypes(include='object'):
                if any(isinstance(v, (tuple, list)) for v in table[column]):
                    table[column] = table[column].map(lambda v: json.dumps(v) if isinstance(v, (tuple, list)) else v)
            path = stage / f'{name}.csv'
            table.to_csv(path, index=False)
            hashes[path.name] = _digest(path)
        info = dict(result['metadata'], snapshot_key=key, files=hashes, analysis_sources=source_hashes())
        manifest = stage/'run_metadata.json'
        manifest.write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        for name in hashes:
            (stage/name).replace(directory/name)
        manifest.replace(directory/manifest.name)


def load_tables(directory, key):
    """Return None for absent/different runs, raise for damaged files in a matching run."""
    directory = Path(directory)
    manifest = directory / 'run_metadata.json'
    if not manifest.is_file():
        return None
    info = json.loads(manifest.read_text(encoding='utf-8'))
    if info.get('snapshot_key') != key or info.get('analysis_sources') != source_hashes():
        return None
    tables = {}
    for name in _TABLES:
        path = directory / f'{name}.csv'
        if not path.is_file() or _digest(path) != info['files'].get(path.name):
            raise ValueError(f'保存結果の検証に失敗しました: {path.name}')
        # Preserve leading zeroes in seeds and the exact integer populations C(N,m).
        frame = pd.read_csv(path, dtype={'seed_0':str, 'seed_1':str, 'pair_id':str,
                                        'population':str, 'population_win':str, 'population_ring':str},
                            float_precision='round_trip')
        for col in ('population', 'population_win', 'population_ring'):
            if col in frame:
                frame[col] = [int(v) for v in frame[col]]
        tables[name] = frame
    return dict(tables, metadata=info)
