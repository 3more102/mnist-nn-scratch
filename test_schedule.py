import unittest

import numpy as np

from nn.optim import CosineSchedule


class CosineScheduleTests(unittest.TestCase):
    def test_final_update_reaches_floor_without_warmup(self):
        schedule = CosineSchedule(.1, 3, min_lr=.02)
        np.testing.assert_allclose([schedule(i) for i in range(4)],
                                   [.1, .06, .02, .02])

    def test_decay_starts_after_warmup_peak_without_repeating_it(self):
        schedule = CosineSchedule(.1, 4, warmup_steps=2, min_lr=.02)
        np.testing.assert_allclose([schedule(i) for i in range(4)],
                                   [.05, .1, .06, .02])

    def test_capped_warmup_still_leaves_a_decay_update(self):
        schedule = CosineSchedule(.1, 2, warmup_steps=100, min_lr=.02)
        np.testing.assert_allclose([schedule(i) for i in range(2)],
                                   [.1, .02])

    def test_one_update_uses_base_rate(self):
        schedule = CosineSchedule(.1, 1, warmup_steps=100, min_lr=.02)
        self.assertEqual(schedule(0), .1)
        self.assertEqual(schedule(1), .02)
