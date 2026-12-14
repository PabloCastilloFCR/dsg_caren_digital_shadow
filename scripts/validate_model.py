import pandas as pd
import numpy as np
import json
import os
from model.thermal_model import ThermalModel


# 1. Cargar Configuración
with open("config/plant_config.json") as f:
    config = json.load(f)

thermal = ThermalModel(config)


def run_validation(csv_path):
    if not os.path.exists(csv_path):
        print(f"Error: No se encuentra el archivo {csv_path}. Ejecuta primero scripts/download_data.py si tienes acceso a la red.")
        return

    df = pd.read_csv(csv_path)
    if '_time' not in df.columns and 'timestamp' in df.columns:
        df = df.rename(columns={'timestamp': '_time'})
    df['_time'] = pd.to_datetime(df['_time'])
    
    results = []
    
    print(f"Prueba exploratoria con {len(df)} puntos; estados reinicializados por fila.")
    
    for i, row in df.iterrows():

        # Estado actual (usando datos reales como entrada al paso t)
        # T_sf_in = T4 (después de bomba de recirculación)
        # T_sf_out = T8 (salida campo solar)
        # P_drum = P5
        # Inicialización estimada suponiendo líquido y vapor saturados.
        # P5 es manométrica; el modelo termodinámico requiere bar absolutos.
        pressure = float(row['P5']) + 1.013
        level = float(row['Nivel'])
        area = np.pi * (thermal.drum_d / 2) ** 2
        volume_liquid = (level / 1000.0) * area
        liquid = thermal.get_water_properties(pressure, x=0)
        vapor = thermal.get_water_properties(pressure, x=1)
        mass_liquid = volume_liquid * liquid['rho']
        mass_vapor = (thermal.drum_vol - volume_liquid) * vapor['rho']
        current_state = {
            "P_drum": pressure,
            "T_drum": row['T5'],
            "T_sf_in": row['T4'],
            "T_sf_out": row['T8'],
            "M_total": mass_liquid + mass_vapor,
            "U_total": mass_liquid * liquid['u'] + mass_vapor * vapor['u'],
        }
        
        inputs = {
            "ghi": row['RAD'],
            "timestamp": row['_time'],
            "t_amb": row['T_AMB'],
            "m_rec": row['CAUDAL'] / 3600.0, # Asumiendo m3/h -> kg/s aprox
            "m_feed": 0.1, # Valor dummy si no hay sensor exacto
            "m_vapor_real": row['CAUDAL VAP'] / 3600.0,
            "valve_open": row['EV FB'],
            "eta_opt": config['collector']['optical_efficiency_0']
        }
        
        # Simular
        pred = thermal.simulate_step(current_state, inputs, dt_min=1)
        
        results.append({
            "time": row['_time'],
            "T8_real": row['T8'],
            "T8_sim": pred['T_sf_out_sim'],
            "Vap_real": row['CAUDAL VAP'],
            "Vap_sim": pred['m_vapor_sim'] * 3600.0,
            "Error_T": pred['T_sf_out_sim'] - row['T8']
        })
        
    res_df = pd.DataFrame(results)
    mae_t = res_df['Error_T'].abs().mean()
    print(f"Diferencia media absoluta de T8 respecto a la misma fila: {mae_t:.2f} °C (no es error de pronóstico)")
    
    res_df.to_csv("data/validation_results.csv", index=False)
    print("Resultados de validación guardados en data/validation_results.csv")

if __name__ == "__main__":
    run_validation("data/processed_2026-04-22.csv")
