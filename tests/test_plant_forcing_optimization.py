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

    def test_missing_negative_radiation_and_other_thresholds_match_full_preparation(self):
        with open('config/plant_config_v2.json') as f:
            cfg = json.load(f)
        df = pd.read_parquet('data/processed_2026-04-13.parquet').iloc[:8].copy()
        df['RAD'] = [0, -1, float('nan'), 0, 50, 150, 250, 0]
        for threshold in (-10, 100, 300):
            for delay in (0, 2):
                with self.subTest(threshold=threshold, delay=delay):
                    options = dict(sub_steps=2, ghi_threshold=threshold,
                                   tracking_delay_min=delay)
                    sim = PlantSimulator(cfg, **options)
                    full = sim._prepare_solar_forcing(df)
                    if delay == 0:
                        # Existing model error for focused NaN, preserved here.
                        with self.assertRaises(NotImplementedError):
                            sim.run(full)
                        with self.assertRaises(NotImplementedError):
                            PlantSimulator(cfg, **options).run(df)
                    else:
                        expected = sim.run(full)
                        actual = PlantSimulator(cfg, **options).run(df)
                        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_explicit_forcing_is_not_recomputed(self):
        with open('config/plant_config_v2.json') as f:
            cfg = json.load(f)
        df = pd.read_parquet('data/processed_2026-04-13.parquet').iloc[:4].copy()
        df['RAD'] = 500.0
        df['_DNI_forcing'] = 600.0
        df['_IAM_forcing'] = 0.8
        sim = PlantSimulator(cfg, sub_steps=2, tracking_delay_min=1)
        with patch.object(sim.model, '_solar', wraps=sim.model._solar) as solar:
            result = sim.run(df)
        self.assertEqual(solar.call_count, 0)
        self.assertTrue((result['DNI_est'] == 600.0).all())


if __name__ == '__main__':
    unittest.main()
