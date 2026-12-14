# Digital Shadow — DSG Caren

Modelo de simulación térmica e hidráulica de una planta DSG (Direct Steam Generation) con campo solar Fresnel, steam drum, recirculación y control de presión/nivel.

El repositorio incluye datos de planta en CSV y Parquet, configuraciones del modelo y ejemplos de simulación sintética y validación con datos reales.

## Clonar y preparar el entorno

Requiere Python 3.9 o superior.

```powershell
git clone https://github.com/PabloCastilloFCR/digital_shadow.git
cd digital_shadow

py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Linux o macOS, activa el entorno con:

```bash
source .venv/bin/activate
```

Ejecuta los comandos desde la carpeta raíz del repositorio, porque los scripts usan rutas relativas como `config/` y `data/`.

## Simulación sintética

Ejecuta una simulación de 120 pasos de un escenario con radiación solar constante, control proporcional de la válvula y control de nivel:

```powershell
python tests/synthetic_test.py
```

El ejemplo usa `config/plant_config.json`, muestra gráficos de presión, apertura de válvula, temperaturas, nivel y producción de vapor, y permanece abierto hasta cerrar la ventana del gráfico.

## Simulación con datos reales

Los datos procesados necesarios ya están incluidos en `data/`, por lo que no es necesario descargar nada para ejecutar este ejemplo:

```powershell
python tests/real_data_test.py
```

El script:

- carga `data/processed_2026-04-22.parquet` (o el CSV equivalente si no está disponible Parquet);
- ejecuta `model.plant_simulator.PlantSimulator` usando `config/plant_config_v2.json`;
- compara variables reales y simuladas;
- guarda el análisis en `tests/energy_gain_analysis_2026-04-22.csv`;
- guarda el gráfico en `tests/validation_2026-04-22.png`.

Para simular otra fecha, cambia `SIM_DATE` al inicio de `tests/real_data_test.py`. Las fechas disponibles corresponden a los archivos `processed_*.csv` y `processed_*.parquet` de `data/`.

### Modelo anterior: entrada solar y validación

La API y `scripts/validate_model.py` usan `model/thermal_model.py`, no el modelo
V2. Entregan GHI medida con `timestamp` y eficiencia óptica base; el modelo
convierte GHI a DNI y aplica su IAM tabulado una vez por predicción. Los
timestamps sin zona se interpretan en la zona configurada de la planta; los que
incluyen zona conservan su instante. La API reporta la DNI y eficiencia
calculadas por el modelo, no mediciones de DNI.

El alias histórico `dni` se mantiene por compatibilidad: sin timestamp se trata
como irradiancia directa; con timestamp se interpreta históricamente como GHI y
se convierte. Los nuevos consumidores deben usar `ghi` y proporcionar timestamp.
Con `ghi` explícita, la ausencia de timestamp o un error en el cálculo solar
genera una excepción en lugar de tratar la GHI silenciosamente como DNI.

El script de validación usa por defecto `data/processed_2026-04-22.csv` y
escribe `data/validation_results.csv`. Es una prueba exploratoria: asume mezcla
saturada al inicializar masa/energía, usa un caudal de alimentación fijo y
conserva una conversión de recirculación heredada cuya unidad debe verificarse.
Reinicializa cada fila y compara el resultado con T8 de esa misma fila, no con
el siguiente instante: su MAE no es un error de pronóstico ni de trayectoria.
La orientación real y las tablas IAM requieren confirmación independiente.
No interpretar los resultados como validación física definitiva ni usarlos para
control de planta. La API tampoco ha sido validada para operación.

## Optimización computacional

`PlantSimulator` conserva el mismo resultado numérico, pero aplica dos
optimizaciones internas:

- las consultas repetidas a IAPWS-IF97 se mantienen en una caché global limitada
  a 131072 entradas, reutilizable entre instancias/candidatos del mismo
  proceso;
- cuando `sub_steps > 1`, DNI e IAM se precalculan una vez por timestamp y se
  reutilizan en todos los sub-pasos;
- el equilibrio subenfriado del steam drum usa Brent (`scipy.optimize.brentq`,
  tolerancia absoluta `1e-8 °C`) cuando existe una raíz acotada. Si no existe,
  conserva la bisección previa; la rama bifásica no se ha modificado.

También se pueden entregar las columnas internas `_DNI_forcing` y
`_IAM_forcing` para reutilizar las forzantes solares entre candidatos de una
calibración. Estas columnas son datos calculados, no mediciones SCADA, y no
forman parte del esquema público de resultados.

En una medición sobre 621 puntos del 2026-04-22, con `sub_steps=5`, el tiempo
bajó de aproximadamente 18.3 s a 9.9 s usando el precálculo automático. La
salida comparada punto a punto no mostró diferencias en las variables
simuladas verificadas.

Una prueba posterior con Brent, sobre tres días históricos y `sub_steps=10`,
midió reducciones de 31–47 % en la simulación con forzantes ya preparadas;
cada caso se midió una vez con caché fría. En las 12 series seleccionadas la
diferencia absoluta máxima por variable fue menor que `1e-5` en su unidad
respectiva. Esto no garantiza equivalencia para todos los estados o umbrales.

## Pruebas y otros ejemplos

Prueba básica del balance de energía del modelo:

```powershell
python tests/test_thermal_model.py
```

Comparación de los factores IAM con el coseno teórico:

```powershell
python scripts/check_iam_cosine.py
```

Prueba exploratoria del modelo anterior con `data/processed_2026-04-22.csv`
(sobrescribe `data/validation_results.csv`):

```powershell
python scripts/validate_model.py
```

## Estructura del repositorio

```text
config/     Configuraciones de la planta y del colector
data/       Datos reales procesados y datos de ejemplo
model/      Modelos térmicos, simulador de planta y controlador
scripts/    Procesamiento, descarga y validación de datos
tests/      Simulaciones de ejemplo, pruebas y resultados
utils/      Utilidades solares
```

## Datos nuevos

La descarga desde InfluxDB está implementada en `scripts/download_data.py` y requiere acceso a la red interna de la planta y sus credenciales. Para trabajar únicamente con los datos ya versionados, no es necesario ejecutar ese script.

Los archivos Parquet están versionados intencionalmente para facilitar la transferencia completa del repositorio.
