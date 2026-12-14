"""Compare working tree with an exact Git baseline, cold-cache interleaved.

PYTHONPATH=. python tests/benchmark_plant_forcing.py
Prints one JSON object per case and a final prefixed MANIFEST line.
The benchmark reads historical data only and prints aggregate results.
"""
import hashlib
import json
import platform
import statistics
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import iapws
from model.plant_simulator import PlantSimulator
from model.thermal_model_v2 import _water_props_iapws_cached

warnings.filterwarnings('ignore')
BASE = '2986b0d3bc2357cc6352c0f70509003bdb0f32a3'
source = subprocess.check_output(['git', 'show', f'{BASE}:model/plant_simulator.py'], text=True)
namespace = {'__package__': 'model', '__name__': 'model._baseline'}
exec(compile(source, 'baseline_plant_simulator.py', 'exec'), namespace)
Baseline = namespace['PlantSimulator']
with open('config/plant_config_v2.json') as f:
    cfg = json.load(f)
paths = sorted(Path('data').glob('processed_2026-*.parquet'))
report = {'baseline': BASE, 'python': platform.python_version(), 'pandas': pd.__version__,
          'pvlib': pvlib.__version__, 'iapws': iapws.__version__,
          'config_sha256': hashlib.sha256(Path('config/plant_config_v2.json').read_bytes()).hexdigest(),
          'candidate_sha256': hashlib.sha256(Path('model/plant_simulator.py').read_bytes()).hexdigest(),
          'thermal_sha256': hashlib.sha256(Path('model/thermal_model_v2.py').read_bytes()).hexdigest(),
          'files': {}, 'cases': []}
for path in paths:
    df = pd.read_parquet(path)
    report['files'][str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'rows': len(df)}
    for steps in (1, 10):
        measurements = {'baseline': [], 'candidate': []}
        captured = {}
        for rep in range(3):
            order = [('baseline', Baseline), ('candidate', PlantSimulator)]
            if rep % 2: order.reverse()
            for name, cls in order:
                _water_props_iapws_cached.cache_clear()
                sim = cls(cfg, sub_steps=steps)
                prep_time = [0.0]
                orig_prep = sim._prepare_solar_forcing
                def prep(data, **kwargs):
                    start = time.perf_counter()
                    result = orig_prep(data, **kwargs)
                    prep_time[0] += time.perf_counter() - start
                    return result
                sim._prepare_solar_forcing = prep
                trace = []
                orig_step = sim.model.simulate_step
                def step(state, inputs, dt_min):
                    out = orig_step(state, inputs, dt_min=dt_min)
                    if rep == 0:
                        trace.append([out[k] for k in ('M_total_new', 'U_total_new', 'x_field_sim')] + [inputs['valve_open'], inputs['m_feed'], inputs['m_rec']])
                    return out
                sim.model.simulate_step = step
                start = time.perf_counter()
                result = sim.run(df)
                elapsed = time.perf_counter() - start
                measurements[name].append({'total': elapsed, 'preparation': prep_time[0], 'run_excluding_preparation': elapsed-prep_time[0], 'cache': _water_props_iapws_cached.cache_info()._asdict()})
                if rep == 0: captured[name] = (result, np.array(trace))
        a, at = captured['baseline']; b, bt = captured['candidate']
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        np.testing.assert_array_equal(at, bt)
        diffs = {}
        for col in a.select_dtypes(include='number'):
            delta = (a[col] - b[col]).abs()
            diffs[col] = None if delta.isna().all() else float(delta.max())
        report['cases'].append({'file': str(path), 'sub_steps': steps, 'measurements': measurements,
                                'speedup_median': statistics.median(x['total'] for x in measurements['baseline']) / statistics.median(x['total'] for x in measurements['candidate']),
                                'max_abs_diff': diffs, 'internal_trace_equal': True,
                                'trace_columns': ['M_total_new', 'U_total_new', 'x_field_sim', 'valve_open', 'm_feed', 'm_rec'],
                                'phase_rows_positive': int((a['X_field_sim'] > 0).sum()),
                                'pump_rows': int(a['pump_active_sim'].sum()), 'valve_rows': int((a['Valve_sim'] > 0).sum())})
        print(json.dumps(report['cases'][-1]), flush=True)
print('MANIFEST', json.dumps({k:v for k,v in report.items() if k != 'cases'}))
