import json
import unittest
from unittest.mock import patch

import pandas as pd

from model.plant_simulator import PlantSimulator


class TestForcingOptimization(unittest.TestCase):
    def test_unfocused_rows_do_not_compute_unused_solar_forcing(self):
        with open('config/plant_config_v2.json') as f:
            cfg = json.load(f)
        df = pd.read_parquet('data/processed_2026-04-13.parquet').iloc[:50].copy()
        df['RAD'] = 100.0  # below tracking threshold throughout
        sim = PlantSimulator(cfg, sub_steps=2)
        original = sim.model._solar
        with patch.object(sim.model, '_solar', wraps=original) as solar:
            result = sim.run(df)
        self.assertEqual(len(result), len(df))
        self.assertEqual(solar.call_count, 0)


    def test_default_preparation_keeps_forcing_reusable(self):
        with open('config/plant_config_v2.json') as f:
            cfg = json.load(f)
        df = pd.read_parquet('data/processed_2026-04-13.parquet').iloc[:2].copy()
        df['RAD'] = 100.0
        sim = PlantSimulator(cfg, sub_steps=2)
        with patch.object(sim.model, '_solar', wraps=sim.model._solar) as solar:
            sim._prepare_solar_forcing(df)
        self.assertEqual(solar.call_count, len(df))

    def test_tracking_changes_match_full_preparation(self):
        with open('config/plant_config_v2.json') as f:
            cfg = json.load(f)
        df = pd.read_parquet('data/processed_2026-04-13.parquet').iloc[:18].copy()
        df['RAD'] = [0, 200, 201, 300, 300, 199, 300, 300, 300,
                     0, 300, 300, 300, 200, 201, 300, 300, 0]
        for delay in (0, 1, 3):
            with self.subTest(delay=delay):
                direct = PlantSimulator(cfg, sub_steps=2, tracking_delay_min=delay)
                prepared = direct._prepare_solar_forcing(df)
                expected = direct.run(prepared)
                actual = PlantSimulator(cfg, sub_steps=2, tracking_delay_min=delay).run(df)
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)


if __name__ == '__main__':
    unittest.main()
