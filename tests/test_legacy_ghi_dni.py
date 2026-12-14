import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from api import api_service
from scripts import validate_model
from model import thermal_model
from utils.solar_utils import SolarUtility


class LegacySolarIntegrationTests(unittest.TestCase):
    def test_ghi_without_timestamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            api_service.thermal.simulate_step(
                {'P_drum': 3.0, 'T_sf_in': 80., 'T_sf_out': 90., 'M_total': 40., 'U_total': 12000.},
                {'ghi': 800., 't_amb': 25., 'eta_opt': 0.632, 'm_rec': 1., 'm_feed': 0., 'valve_open': 0.}, 1,
            )

    def test_ghi_solar_position_error_is_not_relabelled_as_dni(self):
        with patch.object(thermal_model, 'get_solarposition', side_effect=ValueError('invalid time')):
            with self.assertRaisesRegex(ValueError, 'solar'):
                api_service.thermal.simulate_step(
                    {'P_drum': 3.0, 'T_sf_in': 80., 'T_sf_out': 90., 'M_total': 40., 'U_total': 12000.},
                    {'ghi': 800., 'timestamp': '2026-04-22 13:00:00',
                     't_amb': 25., 'eta_opt': 0.632, 'm_rec': 1., 'm_feed': 0., 'valve_open': 0.}, 1,
                )

    def test_dirint_error_is_reported_not_silently_zero(self):
        with patch('utils.solar_utils.irradiance.dirint', side_effect=ValueError('injected')):
            with self.assertRaisesRegex(ValueError, 'solar'):
                api_service.thermal.simulate_step(
                    {'P_drum': 3.0, 'T_sf_in': 80., 'T_sf_out': 90., 'M_total': 40., 'U_total': 12000.},
                    {'ghi': 800., 'timestamp': '2026-04-22 13:00:00',
                     't_amb': 25., 'eta_opt': 0.632, 'm_rec': 1., 'm_feed': 0., 'valve_open': 0.}, 1,
                )

    def test_api_converts_ghi_with_timestamp_for_each_prediction(self):
        state = api_service.PlantState(
            timestamp='2026-04-22 13:00:00', ghi=800.0, t_amb=25.0,
            p_drum=3.0, level=200.0, t_drum_bottom=80.0,
            m_feed=0.0, m_rec=1.0, m_vapor=0.0, valve_open=0.0,
            t_sf_in=80.0, t_sf_out=90.0,
        )
        with patch.object(thermal_model, 'estimate_dni_perez', wraps=thermal_model.estimate_dni_perez) as conversion:
            result = api_service.predict_state(state)
        self.assertEqual(conversion.call_count, 3)
        self.assertTrue(all(call.args[0] == state.ghi for call in conversion.call_args_list))
        self.assertTrue(all(call.args[2].tz is not None for call in conversion.call_args_list))
        for prediction in result['predictions'].values():
            self.assertAlmostEqual(prediction['dni_est'], result['current_calc']['dni_estimated'])
            self.assertGreater(prediction['Q_abs'], 0)
            self.assertAlmostEqual(prediction['eta_total'], result['current_calc']['optical_efficiency'])
            expected_q = (prediction['dni_est'] * api_service.thermal.area * prediction['eta_total']
                          * api_service.config['collector']['optical_loss_factor'] / 1000.)
            self.assertAlmostEqual(prediction['Q_abs'], expected_q)
        location = api_service.config['location']
        expected_dni = SolarUtility(location['latitude'], location['longitude'], location['altitude'],
                                    location['timezone']).estimate_dni(state.ghi, state.timestamp)
        self.assertAlmostEqual(result['current_calc']['dni_estimated'], expected_dni)

    def test_equivalent_timezones_and_zero_ghi(self):
        values = dict(ghi=800.0, t_amb=25.0, p_drum=3.0, level=200.0,
                      t_drum_bottom=80.0, m_feed=0.0, m_rec=1.0, m_vapor=0.0,
                      valve_open=0.0, t_sf_in=80.0, t_sf_out=90.0)
        local = api_service.predict_state(api_service.PlantState(timestamp='2026-04-22T13:00:00-04:00', **values))
        utc = api_service.predict_state(api_service.PlantState(timestamp='2026-04-22T17:00:00+00:00', **values))
        self.assertAlmostEqual(local['current_calc']['dni_estimated'], utc['current_calc']['dni_estimated'])
        dark = api_service.predict_state(api_service.PlantState(timestamp='2026-04-22 02:00:00', **{**values, 'ghi': 0.0}))
        self.assertEqual(dark['current_calc']['dni_estimated'], 0.0)
        self.assertEqual(dark['predictions']['1min']['Q_abs'], 0.0)

    def test_validation_passes_ghi_timestamp_and_base_efficiency(self):
        ts = pd.Timestamp('2026-04-22 13:00:00')
        frame = pd.DataFrame([{'_time': ts, 'RAD': 800., 'T_AMB':25., 'P5':2.,
                               'T4':80.,'T5':90.,'T8':90.,'Nivel':200.,'EV FB':0.,
                               'CAUDAL':100.,'CAUDAL VAP':0.}])
        with patch.object(validate_model.os.path, 'exists', return_value=True), \
             patch.object(validate_model.pd, 'read_csv', return_value=frame), \
             patch.object(pd.DataFrame, 'to_csv'), \
             patch.object(validate_model.thermal, 'simulate_step', wraps=validate_model.thermal.simulate_step) as simulate, \
             patch.object(thermal_model, 'estimate_dni_perez', wraps=thermal_model.estimate_dni_perez) as conversion:
            validate_model.run_validation('synthetic.csv')
        self.assertEqual(simulate.call_count, 1)
        values=simulate.call_args.args[1]
        self.assertEqual(values['ghi'], 800.)
        self.assertEqual(values['timestamp'], ts)
        self.assertEqual(values['eta_opt'], validate_model.config['collector']['optical_efficiency_0'])
        self.assertEqual(conversion.call_count, 1)
        self.assertEqual(conversion.call_args.args[0], 800.)

    def test_validation_with_two_historical_daylight_rows(self):
        root = Path(__file__).resolve().parents[1]
        historical = pd.read_csv(root / 'data' / 'processed_2026-04-22.csv')
        historical = historical.loc[historical['RAD'] > 300].head(2).rename(columns={'timestamp': '_time'})
        self.assertEqual(len(historical), 2)
        with patch.object(validate_model.os.path, 'exists', return_value=True), \
             patch.object(validate_model.pd, 'read_csv', return_value=historical), \
             patch.object(pd.DataFrame, 'to_csv'), \
             patch.object(thermal_model, 'estimate_dni_perez', wraps=thermal_model.estimate_dni_perez) as conversion:
            validate_model.run_validation('historical.csv')
        self.assertEqual(conversion.call_count, 2)
        self.assertEqual([c.args[0] for c in conversion.call_args_list], historical['RAD'].tolist())


if __name__ == '__main__':
    unittest.main()
