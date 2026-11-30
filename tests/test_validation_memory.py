import unittest
from adaptive_point4d.memory_sampling import weighted_memory


class MemoryTest(unittest.TestCase):
    def test_weight_by_actual_duration_not_sample_count(self):
        rows=[{'seconds':0.,'allocated_bytes':10,'reserved_bytes':30},
              {'seconds':1.,'allocated_bytes':10,'reserved_bytes':30},
              {'seconds':10.,'allocated_bytes':20,'reserved_bytes':40}]
        r=weighted_memory(rows)
        self.assertEqual(r['time_average_allocated_bytes'],14.5)
        self.assertEqual(r['time_average_reserved_bytes'],34.5)
        self.assertNotEqual(r['time_average_allocated_bytes'],sum(x['allocated_bytes'] for x in rows)/3)

    def test_zero_duration_and_invalid_values_fail(self):
        for rows in ([],[{'seconds':0,'allocated_bytes':1,'reserved_bytes':1}]*2,
                     [{'seconds':0,'allocated_bytes':-1,'reserved_bytes':1},
                      {'seconds':1,'allocated_bytes':1,'reserved_bytes':1}]):
            with self.assertRaises(ValueError):weighted_memory(rows)

    def test_average_is_clipped_to_exact_policy_runtime_window(self):
        rows=[{'seconds':0.,'allocated_bytes':10,'reserved_bytes':30},
              {'seconds':10.,'allocated_bytes':20,'reserved_bytes':40}]
        r=weighted_memory(rows,(2.,8.))
        self.assertEqual(r['duration_seconds'],6.)
        self.assertEqual(r['time_average_allocated_bytes'],15.)
        self.assertEqual(r['time_average_reserved_bytes'],35.)
