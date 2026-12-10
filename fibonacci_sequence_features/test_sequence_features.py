"""Small exact references and integration invariants (unittest, no scipy)."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import warnings
import numpy as np
import pandas as pd
from sequence_core import *
from sequence_integration import *


class NumericalTests(unittest.TestCase):
    def test_hand_correlations(self):
        self.assertEqual(correlation('0011',(0,1)),0)
        self.assertEqual(correlation('0011',(0,2)),-1)
        self.assertEqual(correlation('0011',(0,1,2)),0)
        self.assertEqual(correlation('0001',(0,1,2)),.5)
        self.assertEqual(substring_distribution('0011',2),{'00':.25,'01':.25,'11':.25,'10':.25})

    def test_brute_all_short_words(self):
        for bits in itertools.product('01',repeat=5):
            x=''.join(bits);s=[2*int(b)-1 for b in x]
            for E in [(0,1),(0,2),(0,1,3),(0,1,2,4)]:
                expected=sum(np.prod([s[(i+d)%5] for d in E]) for i in range(5))/5
                self.assertAlmostEqual(correlation(x,E),expected)
            for L in [1,2,5]:
                counts=Counter(''.join(x[(i+j)%5] for j in range(L)) for i in range(5))
                self.assertEqual(substring_distribution(x,L),{z:c/5 for z,c in counts.items()})

    def test_translation_invariance(self):
        x='00101101'
        for j in range(len(x)):
            y=x[j:]+x[:j]
            for E in [(0,3),(0,2,6),(0,1,3,7)]:self.assertEqual(correlation(x,E),correlation(y,E))
            self.assertEqual(substring_distribution(x,4),substring_distribution(y,4))
            np.testing.assert_allclose(structure_factor(x),structure_factor(y),atol=1e-12)
            self.assertEqual(run_distribution(x,'0'),run_distribution(y,'0'))

    def test_periodic_orbit(self):
        x='010101';E=(0,1,4)
        orbit=set(x[i:]+x[:i] for i in range(len(x)))
        brute=Counter(''.join(w[i] for i in E) for w in orbit)
        self.assertEqual(unique_orbit_size(x),2)
        self.assertEqual(pattern_distribution(x,E),{k:v/len(orbit) for k,v in brute.items()})

    def test_ring_runs(self):
        self.assertEqual(run_distribution('001100','0'),{4:1.0})
        self.assertEqual(run_distribution('000','0'),{3:1.0})
        self.assertEqual(run_distribution('000','1'),{})

    def test_fft_normalization(self):
        x='00101101';N=len(x)
        c=np.array([correlation(x,(0,d)) for d in range(N)])
        np.testing.assert_allclose(np.fft.fft(c).real,structure_factor(x),atol=1e-12)
        self.assertAlmostEqual(structure_factor(x).sum(),N)

    def test_m2_identity(self):
        x,y='000111','010101'
        for d in range(1,6):
            self.assertAlmostEqual(pattern_mismatch(x,y,(0,d)),abs(correlation(x,(0,d))-correlation(y,(0,d)))/2)

    def test_all_moments_reconstruct_distribution(self):
        x='00101101';E=(0,2,5)
        p=pattern_distribution(x,E)
        for z in itertools.product([0,1],repeat=3):
            signs=[2*b-1 for b in z];value=0
            for q in range(4):
                for idx in itertools.combinations(range(3),q):
                    value+=np.prod([signs[j] for j in idx])*correlation(x,[E[j] for j in idx])
            self.assertAlmostEqual(value/8,p.get(''.join(map(str,z)),0))

    def test_pair_enumeration_and_input_checks(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');p=select_pairs(dict(PAIR_MODE='auto',SEED_LENGTH=6,K0=3,K1=3))
        self.assertEqual(len(p),1);self.assertEqual(p.iloc[0].pair_id,'000111__010101')
        self.assertEqual(len(select_pairs(dict(PAIR_MODE='auto',SEED_LENGTH=8,K0=4,K1=4))),27)
        self.assertEqual(inflate('01',2),'10101')
        with self.assertRaises(ValueError):validate_pair('000111','001011')
        with self.assertRaises(ValueError):pattern_distribution('0101',[0,4])
        with self.assertRaises(ValueError):pattern_distribution('0101',[0,0])
        with self.assertRaises(ValueError):inflate('01',-1)

    def test_original_definitions_regression(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('legacy',Path(__file__).parent/'reference/legacy_functions.py')
        legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
        reps=legacy.fixed_weight_representatives(8,4)
        for a,b in itertools.combinations(reps,2):
            self.assertEqual(b in adjacent_classes(a),legacy.obtainable_by_one_adjacent_swap(a,b,True))
        for n in range(6):self.assertEqual(inflate('000111',n),legacy.inflate('000111',n,{'0':'1','1':'10'}))

    def test_high_order_sampling_reproducible(self):
        cfg=dict(PAIR_MODE='manual',SEED_LENGTH=6,K0=3,K1=3,MANUAL_PAIRS=[('000111','010101')],
                 INFLATION_LIST=[0],SUBSTRING_LENGTH_LIST=[2],MAX_TWO_POINT_DISTANCE=99,
                 MAX_THREE_POINT_DISTANCE=5,MAX_CORRELATION_ORDER=4,LONG_RANGE_DISTANCE_MIN=3,
                 MAX_HIGHER_POINT_DISTANCE=5,HIGHER_ORDER_SAMPLES=3,RANDOM_SEED=4)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');p=select_pairs(cfg)
        a=build_features(p,cfg);b=build_features(p,cfg)
        self.assertEqual(len(a['higher']),3)
        self.assertEqual(a['higher'].offsets.tolist(),b['higher'].offsets.tolist())
        self.assertEqual(a['C2'].distance_d.max(),3)
        self.assertEqual(a['summary'].iloc[0].C4_status,'sampled_shapes')

    def test_budget_skips_are_not_zeros(self):
        cfg=dict(PAIR_MODE='manual',SEED_LENGTH=6,K0=3,K1=3,MANUAL_PAIRS=[('000111','010101')],
                 INFLATION_LIST=[0],SUBSTRING_LENGTH_LIST=[2],MAX_TWO_POINT_DISTANCE=5,
                 MAX_THREE_POINT_DISTANCE=5,MAX_CORRELATION_ORDER=3,LONG_RANGE_DISTANCE_MIN=99,
                 MAX_CORRELATION_OPERATIONS=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');a=build_features(select_pairs(cfg),cfg)
        self.assertTrue(a['C3'].empty)
        self.assertTrue(np.isnan(a['summary'].iloc[0].mean_Delta_C3))
        self.assertTrue(np.isnan(a['summary'].iloc[0].long_range_Delta_C2))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.features=pd.DataFrame([dict(pair_id='000111__010101',seed_0='000111',seed_1='010101',inflation_n=1,N=9,mean_Delta_C2=.2)])

    def csv(self,frame):
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup);p=Path(folder.name)/'prior.csv';frame.to_csv(p,index=False);return p

    def test_leading_zeros_and_untrusted_pair_id(self):
        f=self.features.copy();f['pair_id']='old_incorrect_id'
        got=read_checked_csv(self.csv(f),self.features)
        self.assertEqual(got.iloc[0].seed_0,'000111');self.assertEqual(got.iloc[0].pair_id,'000111__010101')

    def test_bad_N_rejected(self):
        f=self.features.copy();f['N']=10
        with self.assertRaises(ValueError):read_checked_csv(self.csv(f),self.features)

    def test_pair_id_only_rejected(self):
        with self.assertRaises(ValueError):read_checked_csv(self.csv(self.features.drop(columns=['seed_0'])),self.features)

    def test_merge_cardinality(self):
        f=pd.concat([self.features,self.features])
        with self.assertRaises(ValueError):attach_features(self.features,f)

    def test_distinct_erasure_protocols_not_collapsed(self):
        rows=[]
        for m in [1,2]:
            for mode in ['arbitrary','contiguous']:
                rows.append(dict(self.features.iloc[0],erasure_size=m,erasure_type=mode,R_KL=.5,calculation_mode='exact'))
        f=adapt_summary(pd.DataFrame(rows),'kl')
        self.assertEqual(len(f),2);self.assertEqual(set(f.erasure_size),{1,2})
        with self.assertRaises(ValueError):adapt_summary(pd.DataFrame(rows+rows),'kl')

    def test_constant_too_small_and_no_pseudoreplication(self):
        f=pd.DataFrame([dict(pair_id=str(i),seed_0='000111',seed_1='010101',inflation_n=1,N=9,erasure_size=2,mean_Delta_C2=float(i),R_KL_arbitrary=1.) for i in range(3)])
        self.assertEqual(correlations(f).iloc[0].status,'constant_or_numerical_zero')
        self.assertEqual(correlations(f.iloc[:2]).iloc[0].status,'too_few_pairs')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');self.assertTrue(correlations(pd.concat([f,f])).empty)


if __name__=='__main__':unittest.main(verbosity=2)
