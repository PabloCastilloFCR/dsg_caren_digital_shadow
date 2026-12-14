import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.thermal_model_v2 import SteamDrumNode


class DrumEquilibriumTests(unittest.TestCase):
    def setUp(self):
        with (ROOT / "config" / "plant_config_v2.json").open() as f:
            config = json.load(f)["steam_drum"]
        self.drum = SteamDrumNode(
            config["diameter_mm"], config["height_mm"],
            config["metal_mass_kg"], config["heat_loss_coeff_w_m2k"],
        )
        self.mass = 40.0
        self.pressure = 3.0

    def energy(self, temperature):
        water = self.drum.water_props(self.pressure, T_C=temperature)
        return self.mass * water["u"] + self.drum.m_metal * self.drum.cp_metal * temperature

    def test_subcooled_equilibrium_uses_brent_and_preserves_energy(self):
        from scipy.optimize import brentq
        energy = self.energy(50.0)
        with patch("model.thermal_model_v2.brentq", wraps=brentq, create=True) as solver:
            pressure, temperature, quality = self.drum._equilibrium(self.mass, energy, self.pressure)
        solver.assert_called_once()
        self.assertEqual(pressure, self.pressure)
        self.assertEqual(quality, 0.0)
        self.assertAlmostEqual(temperature, 50.0, delta=1e-7)
        self.assertAlmostEqual(self.energy(temperature), energy, delta=1e-5)

    def test_unbracketed_subcooled_energy_retains_bisection_boundary(self):
        energy = self.energy(0.01) - 10.0
        with patch("model.thermal_model_v2.brentq", create=True) as solver:
            pressure, temperature, quality = self.drum._equilibrium(self.mass, energy, self.pressure)
        solver.assert_not_called()
        self.assertEqual((pressure, quality), (self.pressure, 0.0))
        self.assertAlmostEqual(temperature, 0.01, delta=1e-6)

    def test_saturated_energy_uses_existing_two_phase_path(self):
        saturated = self.drum.water_props(self.pressure, x=0)
        energy = self.mass * saturated["u"] + self.drum.m_metal * self.drum.cp_metal * saturated["T"]
        with patch("model.thermal_model_v2.brentq", create=True) as solver:
            pressure, temperature, quality = self.drum._equilibrium(self.mass, energy + 100, self.pressure)
        solver.assert_not_called()
        self.assertGreaterEqual(pressure, 1.013)
        self.assertGreater(temperature, 0.0)
        self.assertGreaterEqual(quality, 0.0)
        self.assertLessEqual(quality, 1.0)

    def test_near_saturation_routes_each_side_to_expected_solver(self):
        from scipy.optimize import brentq
        saturated = self.drum.water_props(self.pressure, x=0)
        u_sat = self.mass * saturated["u"] + self.drum.m_metal * self.drum.cp_metal * saturated["T"]
        near_liquid = self.energy(saturated["T"] - 0.02)
        with patch("model.thermal_model_v2.brentq", wraps=brentq) as solver:
            _, temperature, quality = self.drum._equilibrium(self.mass, near_liquid, self.pressure)
            self.assertEqual(solver.call_count, 1)
            self.assertAlmostEqual(temperature, saturated["T"] - 0.02, delta=1e-7)
            self.assertEqual(quality, 0.0)
            self.drum._equilibrium(self.mass, u_sat + 0.001, self.pressure)
            self.assertEqual(solver.call_count, 1)

    def test_subcooled_energy_above_bracket_retains_bisection_boundary(self):
        saturated = self.drum.water_props(self.pressure, x=0)
        upper = saturated["T"] - 0.01
        u_sat = self.mass * saturated["u"] + self.drum.m_metal * self.drum.cp_metal * saturated["T"]
        energy = (self.energy(upper) + u_sat) / 2
        with patch("model.thermal_model_v2.brentq") as solver:
            _, temperature, quality = self.drum._equilibrium(self.mass, energy, self.pressure)
        solver.assert_not_called()
        self.assertEqual(quality, 0.0)
        self.assertAlmostEqual(temperature, upper, delta=1e-6)

    def test_brent_exception_falls_back_to_bisection(self):
        energy = self.energy(50.0)
        with patch("model.thermal_model_v2.brentq", side_effect=ValueError("injected"), create=True):
            pressure, temperature, quality = self.drum._equilibrium(self.mass, energy, self.pressure)
        self.assertEqual((pressure, quality), (self.pressure, 0.0))
        self.assertAlmostEqual(temperature, 50.0, delta=1e-6)
        self.assertAlmostEqual(self.energy(temperature), energy, delta=1e-4)

    def test_endpoint_exception_falls_back_to_bisection(self):
        energy = self.energy(50.0)
        saturation = self.drum.water_props(self.pressure, x=0)['T']
        real = self.drum.water_props
        for endpoint in (0.01, saturation - 0.01):
            def fail_at_endpoint(*args, **kwargs):
                if kwargs.get('T_C') == endpoint:
                    raise ValueError('injected endpoint error')
                return real(*args, **kwargs)
            with self.subTest(endpoint=endpoint), patch.object(self.drum, 'water_props', side_effect=fail_at_endpoint):
                pressure, temperature, quality = self.drum._equilibrium(self.mass, energy, self.pressure)
                self.assertEqual((pressure, quality), (self.pressure, 0.0))
                self.assertAlmostEqual(temperature, 50.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
