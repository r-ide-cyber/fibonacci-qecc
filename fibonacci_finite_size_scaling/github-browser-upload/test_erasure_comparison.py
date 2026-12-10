"""Regression checks for the window/ring experiment and its embedded release data."""
from itertools import combinations
import json
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from erasure_comparison import prepare_comparison, run_comparison
from comparison_refinement import refinement_plan, refine_window_bounds
from comparison_reporting import build_thresholds
from comparison_files import load_tables, save_tables, snapshot_key
from recoverability_kl import LogicalPair, evaluate_orbits


HERE = Path(__file__).resolve().parent


class ComparisonTests(unittest.TestCase):
    def test_exhaustive_matches_full_orbit_reference_and_whole_ring_identity(self):
        settings = dict(INFLATION_LIST=[0], WINDOW_SIZE_LIST=[3, 6], ERASURE_SIZE_LIST=[1, 2, 3, 6])
        pre = prepare_comparison(settings)
        result = run_comparison(pre, run_full=True)
        model = next(iter(pre['models'].values()))
        for row in result['comparison'].itertuples():
            for scope, size in [('win', row.window_size), ('ring', row.N)]:
                start = (row.N-size)//2
                patterns = list(combinations(range(start, start+size), row.erasure_size))
                successes = [evaluate_orbits(model.O0, model.O1, e)['KL_correctable'] for e in patterns]
                self.assertEqual(getattr(row, 'R_'+scope), sum(successes)/len(patterns))
                self.assertEqual(getattr(row, 'population_'+scope), comb(size, row.erasure_size))
            if row.N == row.window_size:
                self.assertEqual(row.pattern_digest_win, row.pattern_digest_ring)
                self.assertEqual(row.R_win, row.R_ring)
        self.assertFalse(result['rates'].query('scope == "ring"').duplicated(['pair_id','N','erasure_size']).any())

    def test_full_window_certificate_reports_zero_draws_and_whole_window_single_trial(self):
        pre = prepare_comparison(dict(INFLATION_LIST=[2], WINDOW_SIZE_LIST=[4], ERASURE_SIZE_LIST=[2,4]))
        comp = run_comparison(pre,run_full=True)['comparison'].set_index('erasure_size')
        self.assertEqual(comp.loc[2, 'mode_win'], 'full_window_proof')
        self.assertEqual((comp.loc[2,'trials_win'],comp.loc[2,'successes_win']),(0,0))
        self.assertEqual(comp.loc[2,'R_win'],1)
        self.assertEqual((comp.loc[4,'mode_win'],comp.loc[4,'population_win'],comp.loc[4,'trials_win']),('exact',1,1))

    def test_sample_shared_relative_draws_and_independent_failure_evidence(self):
        settings = dict(INFLATION_LIST=[6,7], WINDOW_SIZE_LIST=[50], ERASURE_SIZE_LIST=[10],
                        NUM_RANDOM_SAMPLES=100, MAX_EXACT_PATTERNS=2)
        pre = prepare_comparison(settings,reference_dir=HERE/'example_results')
        out = run_comparison(pre,run_full=True)
        c = out['comparison'].set_index('N')
        self.assertEqual(c.at[102,'pattern_digest_win'],c.at[165,'pattern_digest_win'])
        self.assertEqual(c.at[165,'successes_win'],100)
        self.assertFalse(c.at[165,'all_correctable_win'])
        witness = c.at[165,'deterministic_failure_absolute_win']
        self.assertEqual(len(witness),10)
        self.assertFalse(pre['models']['L06_W03_P0001',7].evaluate(witness)['KL_correctable'])
        self.assertLess(c.at[165,'ci95_low_win'],1)

    def test_refinement_brackets_match_all_small_subsets(self):
        pre = prepare_comparison(dict(INFLATION_LIST=[1], WINDOW_SIZE_LIST=[3,5,8],ERASURE_SIZE_LIST=[2,3]))
        plan = refinement_plan(pre,1000)
        refined = refine_window_bounds(pre,plan)
        model = next(iter(pre['models'].values()))
        for row in refined.itertuples():
            actual = max(m for m in range(row.window_size+1)
                         if all(model.evaluate(e)['KL_correctable'] for e in combinations(range(row.window_size),m)))
            self.assertEqual((row.m100_lower,row.m100_upper),(actual,actual))
            self.assertLessEqual(row.shapes_checked,row.max_probes)
        no_budget = refine_window_bounds(pre,refinement_plan(pre,0))
        self.assertFalse(no_budget.shapes_checked.any())

    def test_threshold_retains_unresolved_smaller_size(self):
        # Synthetic evidence exercises a case distinct from the delivered seed pair.
        data = pd.DataFrame([dict(pair_id='p',seed_0='000111',seed_1='010101',inflation_n=n,N=N,
            scope='win',window_size=5, subset_domain_size=5,erasure_size=2,
            mode=mode,trials=trials,successes=trials,all_correctable=cert)
            for n,N,mode,trials,cert in [(1,9,'sampled',10,pd.NA),(2,15,'full_window_proof',0,True)]])
        limits = data[['pair_id','inflation_n','N']].copy(); limits['L_max']=[2,5]
        row = build_thresholds(data,limits)['thresholds'].iloc[0]
        self.assertEqual(row.status,'earlier_unresolved')
        self.assertEqual(row.N_first_certified,15)
        self.assertEqual(row.N_first_sampled_all_success,9)
        self.assertEqual(json.loads(row.possible_first_N_on_grid),[9,15])

    def test_gates_and_snapshot_integrity(self):
        pre=prepare_comparison(dict(INFLATION_LIST=[1],WINDOW_SIZE_LIST=[5],ERASURE_SIZE_LIST=[2]))
        with self.assertRaises(RuntimeError): run_comparison(pre)
        with self.assertRaises(RuntimeError): run_comparison(pre,run_full=True,max_estimated_seconds=1e-12)
        result=run_comparison(pre,run_full=True)
        result['refinement']=refine_window_bounds(pre,refinement_plan(pre,10))
        result.update(build_thresholds(result['rates'],result['lmax'],result['refinement']))
        key=snapshot_key(pre,10)
        with TemporaryDirectory() as t:
            save_tables(result,t,key)
            self.assertIsNone(load_tables(t,key+'mismatch'))
            loaded=load_tables(t,key)
            self.assertEqual(loaded['rates'].seed_0.iloc[0], '000111')
            f=Path(t)/'rates.csv'; f.write_text(f.read_text()+'\n')
            with self.assertRaises(ValueError): load_tables(t,key)

    def test_release_grid_and_concrete_witnesses(self):
        p=next((HERE/'comparison_results').glob('*/run_metadata.json'))
        key=json.loads(p.read_text())['snapshot_key']; r=load_tables(p.parent,key)
        w=r['comparison'].query('window_size == 50')
        self.assertEqual(len(w),30)
        self.assertEqual(set(w.erasure_size),{10,20,30,40,50})
        first=r['thresholds'].query('scope == "win" and window_size == 50')
        self.assertTrue(first.N_first_certified.eq(267).all())
        self.assertTrue(first.status.eq('certified_minimum').all())
        self.assertTrue(r['bounds'].query('scope == "ring"').m100_exact.eq(1).all())
        for row in r['lmax'].itertuples():
            model=LogicalPair(row.seed_0,row.seed_1,row.inflation_n)
            self.assertTrue(model.evaluate(range(row.L_max))['KL_correctable'])
            self.assertFalse(model.evaluate(range(row.L_max+1))['KL_correctable'])
            self.assertFalse(model.evaluate(json.loads(row.ring_witness_absolute))['KL_correctable'])
        all50=w.query('erasure_size == 50').sort_values('N')
        self.assertEqual(list(all50.R_win),[0,0,0,1,1,1])
        self.assertTrue(all50.trials_win.eq(1).all())
        self.assertEqual(int(w.query('N == 699 and erasure_size == 50').iloc[0].population_ring),comb(699,50))


if __name__=='__main__':
    unittest.main()
