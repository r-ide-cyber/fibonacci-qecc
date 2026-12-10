"""Regression checks for certifying a worst case separately from estimating a rate."""
import json
from itertools import combinations
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from recoverability_kl import LogicalPair, generate_erasure_patterns, wilson
from width_bounds import build_bounds, select_requirement
from width_rates import run_width_rates


class WindowSweepTests(unittest.TestCase):
    def test_small_rings_agree_with_direct_kl_for_every_width(self):
        for depth in (0, 1):
            model = LogicalPair('000111', '010101', depth)
            N = model.N
            with TemporaryDirectory() as dest:
                table = run_width_rates(dest, widths=range(1, N+1), erasures=range(1, N+1),
                                        depths=[depth])
            for row in table.itertuples():
                sites = range(row.W)
                successes = sum(model.evaluate(E)['KL_correctable']
                                for E in combinations(sites, row.m))
                self.assertTrue(row.is_exact)
                self.assertEqual(row.population, comb(row.W, row.m))
                self.assertEqual(row.exact_successes, successes)
                self.assertAlmostEqual(row.rate, successes / row.population)
                if row.failure_example_relative:
                    witness = json.loads(row.failure_example_relative)
                    self.assertEqual(len(witness), row.m)
                    shifted = sorted((x - 1) % N for x in witness)
                    self.assertFalse(model.evaluate(shifted)['KL_correctable'])

    def test_sample_and_wilson_match_direct_draws(self):
        with TemporaryDirectory() as dest:
            rates = run_width_rates(dest, widths=[20], erasures=[10], depths=[5],
                                    samples=125, exact_limit=1, random_seed=12)
        row = rates[rates.m == 10].iloc[0]
        model = LogicalPair('000111', '010101', 5)
        draws = generate_erasure_patterns(20, 10, 'random', 1, 125, 12)
        count = sum(model.evaluate(sites)['KL_correctable'] for sites in draws)
        self.assertFalse(row.is_exact)
        self.assertEqual(row.successes, count)
        self.assertEqual(row.trials, 125)
        lo, hi = wilson(count, 125)
        self.assertAlmostEqual(row.ci95_low, lo)
        self.assertAlmostEqual(row.ci95_high, hi)

    def test_certified_boundaries_and_minimum_sizes(self):
        with TemporaryDirectory() as dest:
            bounds, thresholds, requirements = build_bounds(dest)
            evidence = json.loads((Path(dest) / 'bound_evidence.json').read_text())
        self.assertEqual(len(bounds), 1728)
        for certificate in evidence['certificates']:
            self.assertEqual(certificate['minimum_distance'], 6)
            N, L, d = (certificate[k] for k in ('N', 'L_max', 'd2'))
            values = bounds[bounds.N == N].set_index('W')
            self.assertEqual(values.index.tolist(), list(range(1, N+1)))
            for W, expected in [(1, 1), (L, L), (L+1, 5), (d, 5), (d+1, 1), (N, 1)]:
                self.assertEqual(values.at[W, 'm100_lower'], expected)
                self.assertEqual(values.at[W, 'm100_upper'], expected)
        check = bounds[bounds.N == 165].set_index('W')
        self.assertEqual(check.at[50, 'm100_exact'], 5)
        self.assertEqual(check.at[100, 'm100_exact'], 1)
        threshold = thresholds.query('W == 100 and m == 90').iloc[0]
        self.assertEqual(threshold.first_proven_N, 432)
        self.assertEqual(requirements.query('status == "proven"').N.min(), 432)
        self.assertEqual(requirements.set_index('N').at[432, 'W_req'], 108)
        self.assertTrue(select_requirement(bounds, 1, 2).first_proven_N.isna().all())
        self.assertTrue(select_requirement(bounds, 1, 700).status.eq('infeasible').all())


if __name__ == '__main__':
    unittest.main()
