import unittest

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.plant_simulator import PlantSimulator
from utils.solar_utils import SolarUtility


ROOT = Path(__file__).resolve().parents[1]


class GhiDniTests(unittest.TestCase):
    def test_thermal_model_accepts_ghi_and_reports_converted_dni(self):
        with (ROOT / "config" / "plant_config_v2.json").open() as f:
            config = json.load(f)

        simulator = PlantSimulator(config, sub_steps=1)
        first_row = pd.Series({"T4": 40.0, "T8": 100.0, "Nivel": 200.0, "P5": 2.0})
        state = simulator.init_state(first_row)
        timestamp = pd.Timestamp("2026-11-20 13:00:00", tz="America/Santiago")
        ghi = 800.0

        result = simulator.model.simulate_step(
            state,
            {
                "timestamp": timestamp,
                "ghi": ghi,
                "t_amb": 25.0,
                "m_rec": simulator.m_rec_nominal,
                "m_feed": 0.0,
                "valve_open": 0.0,
                "eta_opt": config["collector"]["optical_efficiency_0"],
                "T_feed": 15.0,
            },
            dt_min=1.0,
        )

        expected_dni = SolarUtility(
            config["location"]["latitude"],
            config["location"]["longitude"],
            config["location"]["altitude"],
            config["location"]["timezone"],
        ).estimate_dni(ghi, timestamp)

        self.assertAlmostEqual(result["dni_est"], expected_dni, places=7)
        self.assertNotAlmostEqual(result["dni_est"], ghi, places=7)

    def test_precomputed_solar_forcing_matches_direct_calculation(self):
        with (ROOT / "config" / "plant_config_v2.json").open() as f:
            config = json.load(f)

        simulator = PlantSimulator(config, sub_steps=1)
        first_row = pd.Series({"T4": 40.0, "T8": 100.0, "Nivel": 200.0, "P5": 2.0})
        timestamp = pd.Timestamp("2026-11-20 13:00:00", tz="America/Santiago")
        forcing = simulator.model._solar(800.0, timestamp, 1.0)
        base_inputs = {
            "timestamp": timestamp,
            "ghi": 800.0,
            "t_amb": 25.0,
            "m_rec": simulator.m_rec_nominal,
            "m_feed": 0.0,
            "valve_open": 0.0,
            "eta_opt": config["collector"]["optical_efficiency_0"],
            "T_feed": 15.0,
        }
        direct = simulator.model.simulate_step(
            simulator.init_state(first_row), base_inputs, dt_min=1.0
        )
        prepared_inputs = {**base_inputs, "dni_eff": forcing[1], "iam_factor": forcing[2]}
        prepared = simulator.model.simulate_step(
            simulator.init_state(first_row), prepared_inputs, dt_min=1.0
        )

        for key in ("P_drum_sim", "T_drum_sim", "T_field_sim", "Q_abs", "Q_gain_ent"):
            self.assertAlmostEqual(direct[key], prepared[key], places=10)


if __name__ == "__main__":
    unittest.main()
