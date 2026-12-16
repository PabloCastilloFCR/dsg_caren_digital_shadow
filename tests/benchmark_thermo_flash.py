"""Repro: PYTHONPATH=. python tests/benchmark_thermo_flash.py

Compara el flash público original con la caché candidata, limpiando ambas
cachés en cada corrida. Registra TODAS las salidas de cada subpaso y la tabla
pública completa; no escribe datos históricos ni modifica el simulador.
Incluye instrumentación y monkey-patching global temporal: ejecutar en un
proceso independiente y no interpretar sus tiempos como latencia de producción.
"""
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model.plant_simulator import PlantSimulator
from model.thermal_model_v2 import SolarFieldNode, ThermalModelV2, _water_props_iapws_cached

DATES = ('2026-04-13', '2026-06-14')
SUB_STEPS = (1, 10)
REPEATS = 2
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(df, config, steps, cached):
    flash = SolarFieldNode.fluid_state
    original_step = ThermalModelV2.simulate_step
    original_prepare = PlantSimulator._prepare_solar_forcing
    original_gain = PlantSimulator._enthalpy_gain
    trace = []
    timing = {'solar_prepare': 0.0, 'post_enthalpy_gain': 0.0, 'simulate_step': 0.0}

    def step(model, state, inputs, dt_min):
        start = time.perf_counter()
        out = original_step(model, state, inputs, dt_min)
        timing['simulate_step'] += time.perf_counter() - start
        trace.append(out.copy())
        return out

    def prepare(self, df, **kwargs):
        start = time.perf_counter()
        try:
            return original_prepare(self, df, **kwargs)
        finally:
            timing['solar_prepare'] += time.perf_counter() - start

    def gain(sim, row):
        start = time.perf_counter()
        try:
            return original_gain(sim, row)
        finally:
            timing['post_enthalpy_gain'] += time.perf_counter() - start

    _water_props_iapws_cached.cache_clear()
    flash.cache_clear()
    SolarFieldNode.fluid_state = staticmethod(flash if cached else flash.__wrapped__)
    ThermalModelV2.simulate_step = step
    PlantSimulator._prepare_solar_forcing = prepare
    PlantSimulator._enthalpy_gain = gain
    try:
        start = time.perf_counter()
        result = PlantSimulator(config, sub_steps=steps).run(df)
        timing['total'] = time.perf_counter() - start
        return result, pd.DataFrame(trace), timing, flash.cache_info()._asdict(), _water_props_iapws_cached.cache_info()._asdict()
    finally:
        SolarFieldNode.fluid_state = staticmethod(flash)
        ThermalModelV2.simulate_step = original_step
        PlantSimulator._prepare_solar_forcing = original_prepare
        PlantSimulator._enthalpy_gain = original_gain


def compare(a, b):
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    maxima = {}
    for col in a:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x):
            xa, ya = x.to_numpy(), y.to_numpy()
            assert np.array_equal(np.isnan(xa), np.isnan(ya)), col
            assert np.array_equal(xa, ya, equal_nan=True), col
            finite = np.isfinite(xa) & np.isfinite(ya)
            maxima[col] = float(np.max(np.abs(xa[finite] - ya[finite]))) if finite.any() else None
        else:
            assert x.equals(y), col
    return maxima


def main():
    config_file = ROOT / 'config/plant_config_v2.json'
    config = json.loads(config_file.read_text())
    print('python', platform.python_version(), 'versions', {p: importlib.metadata.version(p) for p in ('iapws', 'numpy', 'pandas', 'scipy', 'pvlib')}, flush=True)
    print('sha256', {str(p.relative_to(ROOT)): digest(p) for p in (config_file, ROOT / 'model/thermal_model_v2.py', ROOT / 'model/plant_simulator.py')}, flush=True)
    for date in DATES:
        path = ROOT / f'data/processed_{date}.parquet'
        df = pd.read_parquet(path)
        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
        print('input', date, len(df), digest(path), flush=True)
        for steps in SUB_STEPS:
            reference = None
            for repeat in range(REPEATS):
                order = (False, True) if repeat % 2 == 0 else (True, False)
                for cached in order:
                    result, trace, timing, flash_info, water_info = run(df, config, steps, cached)
                    print('run', date, steps, repeat, 'cached' if cached else 'baseline', json.dumps(timing), 'flash', flash_info, 'water', water_info, flush=True)
                    if reference is None:
                        reference = result, trace
                    public_diff = compare(reference[0], result)
                    trace_diff = compare(reference[1], trace)
            print('max_abs_public', date, steps, json.dumps(public_diff, sort_keys=True), flush=True)
            print('max_abs_substeps', date, steps, len(reference[1]), json.dumps(trace_diff, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
