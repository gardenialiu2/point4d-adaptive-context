from dataclasses import replace
import unittest
import numpy as np
from adaptive_point4d.contracts import GroundTruth, SequenceManifest, QuerySpec
from adaptive_point4d.redesign_cohorts import canonical_family, rank_frozen_queries


class CohortTest(unittest.TestCase):
    def test_family_aliases_exclude_related_views(self):
        for a,b in [('ani1_new_f','ani1_new_'),('r4_new_f','character4'),('kg_ego1','kg_ego2'),
                    ('scene_d78_0318_3rd','scene_d78_ego1'),('r1_new_','pointodyssey-r1')]:
            self.assertEqual(canonical_family(a),canonical_family(b))

    def fixtures(self):
        frames=list(range(12));ids=[f'p{i}' for i in range(32)]
        m=SequenceManifest('0.3','clip','family','train','short_occlusion','selected_existing',frames,1,294,518,
            [QuerySpec(i,(1.,1.),'person') for i in ids],'unused.json','frame0_camera',8,[32,48,64,80,96,128])
        vis=np.ones((12,32),bool);vis[2:6]=False
        valid=np.ones_like(vis);valid[4]=False
        g=GroundTruth('0.1','clip','frame0_camera',frames,ids,np.ones((12,32,3)),vis,valid)
        return m,g

    def test_invalid_breaks_occlusion_runs_and_denominator_is_valid(self):
        m,g=self.fixtures();r=rank_frozen_queries(m,g)
        self.assertAlmostEqual(r['median_occlusion_fraction'],3/11)
        self.assertEqual(r['median_longest_occlusion_frames'],2)
        self.assertEqual(r['query_ids'],g.query_ids)

    def test_frozen_query_mismatch_or_initial_invisibility_fails(self):
        m,g=self.fixtures()
        with self.assertRaises(ValueError): rank_frozen_queries(m,replace(g,query_ids=list(reversed(g.query_ids))))
        g.visibility[0,0]=False
        with self.assertRaises(ValueError): rank_frozen_queries(m,g)


if __name__=='__main__':unittest.main()
