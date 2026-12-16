import unittest
from unittest.mock import patch

from iapws import IAPWS97
from model.thermal_model_v2 import SolarFieldNode


class FluidFlashCacheTests(unittest.TestCase):
    def setUp(self):
        if hasattr(SolarFieldNode.fluid_state, 'cache_clear'):
            SolarFieldNode.fluid_state.cache_clear()

    def test_identical_flash_reuses_result_and_distinct_inputs_do_not(self):
        with patch('model.thermal_model_v2.IAPWS97', wraps=IAPWS97) as iapws:
            first = SolarFieldNode.fluid_state(3.0, 200.0)
            self.assertEqual(first, SolarFieldNode.fluid_state(3.0, 200.0))
            SolarFieldNode.fluid_state(3.0, 201.0)
            SolarFieldNode.fluid_state(3.1, 200.0)
            self.assertEqual(iapws.call_count, 3)

    def test_liquid_two_phase_vapor_match_public_iapws(self):
        pressure = 3.0
        for enthalpy in (200.0, 1200.0, 2800.0):
            with self.subTest(enthalpy=enthalpy):
                s = IAPWS97(P=pressure / 10, h=enthalpy)
                self.assertEqual(SolarFieldNode.fluid_state(pressure, enthalpy),
                                 (s.T - 273.15, s.x, s.rho))

    def test_failure_not_cached_and_cache_bounded(self):
        for _ in range(2):
            with self.assertRaises(NotImplementedError):
                SolarFieldNode.fluid_state(-1.0, 200.0)
        info = SolarFieldNode.fluid_state.cache_info()
        self.assertEqual(info.misses, 2)
        self.assertEqual(info.currsize, 0)
        self.assertEqual(info.maxsize, 131072)


if __name__ == '__main__':
    unittest.main()
