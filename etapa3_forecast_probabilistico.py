"""
================================================================================
ETAPA 3: FORECASTING PROBABILÍSTICO
================================================================================
Implementa dos enfoques complementarios:

3A. INTERVALOS DE PREDICCIÓN
    - Monte Carlo: Propaga incertidumbre paramétrica
    - Bootstrap de residuos: Genera trayectorias alternativas
    
3B. PROBABILIDAD DE DIRECCIÓN/EVENTO
    - Derivado de Monte Carlo: P(sube), P(baja), P(cruce umbral)
    - Cadena de Markov: Modelo explícito de transiciones
"""

import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# ESTRUCTURAS DE DATOS
# =============================================================================

@dataclass
class PronosticoStep:
    """Pronóstico para un paso temporal específico"""
    fecha: pd.Timestamp
    horizonte: int  # t+h
    punto_estimado: float
    # Intervalos de predicción
    intervalo_50: Tuple[float, float]  # P25-P75
    intervalo_80: Tuple[float, float]  # P10-P90
    intervalo_95: Tuple[float, float]  # P2.5-P97.5
    # Probabilidades de dirección
    prob_sube: float
    prob_baja: float
    prob_estable: float  # Cambio < umbral
    # Probabilidades de evento (cruce de umbral)
    prob_cruce_umbral: Optional[float] = None
    umbral_evaluado: Optional[float] = None
    # Confianza
    indice_confianza: float = 0.0
    # Markov (si aplica)
    prob_markov_sube: Optional[float] = None
    prob_markov_baja: Optional[float] = None


@dataclass 
class ResultadoForecast:
    """Resultado completo del forecasting probabilístico"""
    indicador: str
    fecha_inicio: pd.Timestamp
    n_simulaciones: int
    horizonte_total: int
    pronosticos: List[PronosticoStep]
    trayectorias_mc: np.ndarray  # Shape: (n_sims, horizonte)
    matriz_transicion_markov: Optional[np.ndarray] = None
    metricas_resumen: Dict = field(default_factory=dict)


# =============================================================================
# 3A. INTERVALOS DE PREDICCIÓN
# =============================================================================

class MonteCarloForecaster:
    """
    Genera pronósticos probabilísticos usando simulación Monte Carlo.
    
    Asume que tienes un modelo base (Prophet, ARIMA, etc.) que genera:
    - Pronóstico puntual (yhat)
    - Residuos históricos para estimar distribución del error
    """
    
    def __init__(self, n_simulaciones: int = 1000, seed: int = 42):
        self.n_simulaciones = n_simulaciones
        self.seed = seed
        np.random.seed(seed)
    
    def estimar_distribucion_error(self, residuos: np.ndarray) -> Tuple[str, dict]:
        """
        Estima la mejor distribución para los residuos.
        
        Returns:
            (nombre_distribucion, parametros)
        """
        # Probar diferentes distribuciones
        distribuciones = ['norm', 't', 'laplace']
        mejor_dist = 'norm'
        mejor_aic = np.inf
        mejores_params = {}
        
        for dist_name in distribuciones:
            try:
                dist = getattr(stats, dist_name)
                params = dist.fit(residuos)
                
                # Calcular log-likelihood y AIC
                ll = np.sum(dist.logpdf(residuos, *params))
                k = len(params)
                aic = 2 * k - 2 * ll
                
                if aic < mejor_aic:
                    mejor_aic = aic
                    mejor_dist = dist_name
                    mejores_params = params
            except:
                continue
        
        return mejor_dist, mejores_params
    
    def simular_trayectorias(self, 
                             pronostico_base: np.ndarray,
                             residuos: np.ndarray,
                             horizonte: int,
                             usar_correlacion_temporal: bool = True) -> np.ndarray:
        """
        Genera N trayectorias simuladas.
        
        Args:
            pronostico_base: Pronóstico puntual del modelo base (shape: horizonte,)
            residuos: Residuos históricos del modelo
            horizonte: Número de pasos a pronosticar
            usar_correlacion_temporal: Si True, considera autocorrelación en errores
        
        Returns:
            Matriz de trayectorias (n_simulaciones, horizonte)
        """
        n_sims = self.n_simulaciones
        
        # Estimar distribución de errores
        dist_name, dist_params = self.estimar_distribucion_error(residuos)
        dist = getattr(stats, dist_name)
        
        # Generar errores simulados
        if usar_correlacion_temporal:
            # Considerar autocorrelación de residuos
            autocorr = np.corrcoef(residuos[:-1], residuos[1:])[0, 1]
            autocorr = max(0, min(0.9, autocorr))  # Limitar entre 0 y 0.9
            
            errores = np.zeros((n_sims, horizonte))
            errores[:, 0] = dist.rvs(*dist_params, size=n_sims)
            
            for t in range(1, horizonte):
                innovacion = dist.rvs(*dist_params, size=n_sims)
                errores[:, t] = autocorr * errores[:, t-1] + np.sqrt(1 - autocorr**2) * innovacion
        else:
            errores = dist.rvs(*dist_params, size=(n_sims, horizonte))
        
        # Factor de incertidumbre creciente con el horizonte
        factor_horizonte = np.sqrt(1 + 0.1 * np.arange(horizonte))
        errores = errores * factor_horizonte
        
        # Generar trayectorias
        trayectorias = pronostico_base + errores
        
        return trayectorias
    
    def calcular_intervalos(self, trayectorias: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calcula intervalos de predicción a partir de trayectorias simuladas.
        
        Returns:
            Diccionario con percentiles para cada paso temporal
        """
        return {
            'p2.5': np.percentile(trayectorias, 2.5, axis=0),
            'p10': np.percentile(trayectorias, 10, axis=0),
            'p25': np.percentile(trayectorias, 25, axis=0),
            'p50': np.percentile(trayectorias, 50, axis=0),
            'p75': np.percentile(trayectorias, 75, axis=0),
            'p90': np.percentile(trayectorias, 90, axis=0),
            'p97.5': np.percentile(trayectorias, 97.5, axis=0),
            'media': np.mean(trayectorias, axis=0),
            'std': np.std(trayectorias, axis=0)
        }


class BootstrapForecaster:
    """
    Genera pronósticos usando Bootstrap de residuos.
    
    Útil cuando:
    - No se asume distribución paramétrica de errores
    - Se quiere preservar la estructura empírica de los residuos
    """
    
    def __init__(self, n_bootstrap: int = 1000, block_size: int = 3, seed: int = 42):
        """
        Args:
            n_bootstrap: Número de muestras bootstrap
            block_size: Tamaño de bloque para block bootstrap (preserva autocorrelación)
        """
        self.n_bootstrap = n_bootstrap
        self.block_size = block_size
        self.seed = seed
        np.random.seed(seed)
    
    def block_bootstrap_residuos(self, residuos: np.ndarray, 
                                  longitud_requerida: int) -> np.ndarray:
        """
        Genera una secuencia de residuos usando block bootstrap.
        Preserva la estructura de autocorrelación local.
        """
        n = len(residuos)
        n_blocks = int(np.ceil(longitud_requerida / self.block_size))
        
        # Seleccionar bloques aleatorios
        starts = np.random.randint(0, n - self.block_size + 1, size=n_blocks)
        blocks = [residuos[s:s + self.block_size] for s in starts]
        
        # Concatenar y recortar
        bootstrap_residuos = np.concatenate(blocks)[:longitud_requerida]
        
        return bootstrap_residuos
    
    def generar_trayectorias(self, 
                             pronostico_base: np.ndarray,
                             residuos: np.ndarray,
                             horizonte: int) -> np.ndarray:
        """
        Genera trayectorias bootstrap.
        """
        trayectorias = np.zeros((self.n_bootstrap, horizonte))
        
        # Factor de incertidumbre creciente
        factor_horizonte = np.sqrt(1 + 0.15 * np.arange(horizonte))
        
        for i in range(self.n_bootstrap):
            boot_residuos = self.block_bootstrap_residuos(residuos, horizonte)
            trayectorias[i] = pronostico_base + boot_residuos * factor_horizonte
        
        return trayectorias


# =============================================================================
# 3B. PROBABILIDAD DE DIRECCIÓN Y EVENTOS
# =============================================================================

class ProbabilidadDireccion:
    """
    Calcula probabilidades de dirección a partir de simulaciones Monte Carlo.
    """
    
    def __init__(self, umbral_estable_pct: float = 1.0):
        """
        Args:
            umbral_estable_pct: Cambio porcentual mínimo para considerar sube/baja
        """
        self.umbral_estable = umbral_estable_pct / 100
    
    def calcular_probabilidades(self, 
                                 trayectorias: np.ndarray,
                                 valor_actual: float) -> Dict[int, Dict[str, float]]:
        """
        Calcula P(sube), P(baja), P(estable) para cada horizonte.
        
        Args:
            trayectorias: Matriz (n_sims, horizonte) de valores simulados
            valor_actual: Último valor observado
        
        Returns:
            Diccionario {horizonte: {'sube': p, 'baja': p, 'estable': p}}
        """
        n_sims, horizonte = trayectorias.shape
        resultados = {}
        
        for h in range(horizonte):
            valores_h = trayectorias[:, h]
            cambio_pct = (valores_h - valor_actual) / valor_actual
            
            n_sube = np.sum(cambio_pct > self.umbral_estable)
            n_baja = np.sum(cambio_pct < -self.umbral_estable)
            n_estable = n_sims - n_sube - n_baja
            
            resultados[h + 1] = {
                'sube': n_sube / n_sims,
                'baja': n_baja / n_sims,
                'estable': n_estable / n_sims
            }
        
        return resultados
    
    def probabilidad_cruce_umbral(self,
                                   trayectorias: np.ndarray,
                                   umbral: float,
                                   tipo: str = 'menor') -> Dict[int, float]:
        """
        Calcula P(valor < umbral) o P(valor > umbral) para cada horizonte.
        
        Args:
            trayectorias: Matriz de simulaciones
            umbral: Valor del umbral regulatorio o de negocio
            tipo: 'menor' para P(X < umbral), 'mayor' para P(X > umbral)
        
        Returns:
            Diccionario {horizonte: probabilidad}
        """
        n_sims, horizonte = trayectorias.shape
        resultados = {}
        
        for h in range(horizonte):
            if tipo == 'menor':
                n_cruces = np.sum(trayectorias[:, h] < umbral)
            else:
                n_cruces = np.sum(trayectorias[:, h] > umbral)
            
            resultados[h + 1] = n_cruces / n_sims
        
        return resultados


class CadenaMarkovDireccion:
    """
    Modelo de Cadena de Markov para probabilidades de transición
    entre estados (Sube, Baja, Estable).
    
    Captura la "memoria" de la serie: si subió el mes pasado,
    ¿cuál es la probabilidad de que siga subiendo?
    """
    
    ESTADOS = ['baja', 'estable', 'sube']
    
    def __init__(self, umbral_cambio_pct: float = 1.0):
        """
        Args:
            umbral_cambio_pct: Cambio mínimo para clasificar como sube/baja
        """
        self.umbral = umbral_cambio_pct / 100
        self.matriz_transicion: Optional[np.ndarray] = None
        self.distribucion_estacionaria: Optional[np.ndarray] = None
    
    def _clasificar_cambio(self, cambio_pct: float) -> int:
        """Clasifica cambio en índice de estado: 0=baja, 1=estable, 2=sube"""
        if cambio_pct < -self.umbral:
            return 0  # baja
        elif cambio_pct > self.umbral:
            return 2  # sube
        else:
            return 1  # estable
    
    def ajustar(self, serie: pd.Series) -> 'CadenaMarkovDireccion':
        """
        Estima matriz de transición a partir de la serie histórica.
        
        Args:
            serie: Serie temporal de valores
        
        Returns:
            self (para encadenamiento)
        """
        # Calcular cambios porcentuales
        cambios = serie.pct_change().dropna()
        
        # Clasificar cada cambio
        estados = [self._clasificar_cambio(c) for c in cambios]
        
        # Contar transiciones
        n_estados = 3
        conteos = np.zeros((n_estados, n_estados))
        
        for i in range(len(estados) - 1):
            conteos[estados[i], estados[i + 1]] += 1
        
        # Normalizar para obtener probabilidades (con suavizado Laplace)
        conteos += 0.1  # Suavizado para evitar probabilidades cero
        self.matriz_transicion = conteos / conteos.sum(axis=1, keepdims=True)
        
        # Calcular distribución estacionaria
        self._calcular_distribucion_estacionaria()
        
        return self
    
    def _calcular_distribucion_estacionaria(self):
        """Calcula distribución estacionaria de la cadena"""
        if self.matriz_transicion is None:
            return
        
        # Resolver π = πP mediante valores propios
        eigenvalues, eigenvectors = np.linalg.eig(self.matriz_transicion.T)
        
        # Buscar eigenvector correspondiente a eigenvalue = 1
        idx = np.argmin(np.abs(eigenvalues - 1))
        stationary = np.real(eigenvectors[:, idx])
        stationary = stationary / stationary.sum()
        
        self.distribucion_estacionaria = stationary
    
    def predecir_probabilidades(self, 
                                 estado_actual: int,
                                 horizonte: int) -> Dict[int, Dict[str, float]]:
        """
        Predice probabilidades de estado para cada horizonte futuro.
        
        Args:
            estado_actual: Índice del estado actual (0, 1, o 2)
            horizonte: Número de pasos a predecir
        
        Returns:
            {horizonte: {'baja': p, 'estable': p, 'sube': p}}
        """
        if self.matriz_transicion is None:
            raise ValueError("Debe ajustar el modelo primero con .ajustar()")
        
        resultados = {}
        
        # Distribución inicial (one-hot del estado actual)
        dist = np.zeros(3)
        dist[estado_actual] = 1.0
        
        for h in range(1, horizonte + 1):
            # Multiplicar por matriz de transición
            dist = dist @ self.matriz_transicion
            
            resultados[h] = {
                'baja': dist[0],
                'estable': dist[1],
                'sube': dist[2]
            }
        
        return resultados
    
    def obtener_estado_actual(self, serie: pd.Series) -> int:
        """Determina el estado actual basado en el último cambio"""
        if len(serie) < 2:
            return 1  # estable por defecto
        
        ultimo_cambio = (serie.iloc[-1] - serie.iloc[-2]) / serie.iloc[-2]
        return self._clasificar_cambio(ultimo_cambio)


# =============================================================================
# ÍNDICE DE CONFIANZA
# =============================================================================

def calcular_indice_confianza(horizonte: int,
                               nivel_caos: str,
                               amplitud_intervalo_pct: float,
                               tipo_serie: str) -> float:
    """
    Calcula índice de confianza del pronóstico (0-100%).
    
    Factores:
    - Horizonte: decae con la distancia
    - Nivel de caos: penaliza series caóticas
    - Amplitud del intervalo: intervalos anchos = menor confianza
    - Tipo de serie: series estables tienen mayor confianza base
    """
    # Base por tipo de serie
    base = {
        'estable': 90,
        'mixta': 75,
        'caotica': 60
    }.get(tipo_serie, 75)
    
    # Decay por horizonte (exponencial)
    factor_horizonte = np.exp(-0.08 * horizonte)
    
    # Penalización por caos
    factor_caos = {
        'bajo': 1.0,
        'medio': 0.85,
        'alto': 0.65
    }.get(nivel_caos, 0.85)
    
    # Penalización por amplitud de intervalo
    # Si el intervalo es >20% del valor, penalizar
    factor_amplitud = max(0.5, 1 - amplitud_intervalo_pct / 40)
    
    confianza = base * factor_horizonte * factor_caos * factor_amplitud
    
    return max(0, min(100, confianza))


# =============================================================================
# ORQUESTADOR PRINCIPAL
# =============================================================================

class ForecastProbabilistico:
    """
    Clase principal que orquesta todo el proceso de forecasting probabilístico.
    """
    
    def __init__(self,
                 n_simulaciones: int = 1000,
                 umbral_direccion_pct: float = 1.0,
                 seed: int = 42):
        """
        Args:
            n_simulaciones: Número de simulaciones Monte Carlo
            umbral_direccion_pct: Umbral para clasificar sube/baja
            seed: Semilla para reproducibilidad
        """
        self.n_simulaciones = n_simulaciones
        self.umbral_direccion = umbral_direccion_pct
        self.seed = seed
        
        # Componentes
        self.mc_forecaster = MonteCarloForecaster(n_simulaciones, seed)
        self.bootstrap_forecaster = BootstrapForecaster(n_simulaciones, seed=seed)
        self.prob_direccion = ProbabilidadDireccion(umbral_direccion_pct)
        self.markov = CadenaMarkovDireccion(umbral_direccion_pct)
    
    def generar_forecast(self,
                         serie: pd.Series,
                         pronostico_base: np.ndarray,
                         residuos: np.ndarray,
                         horizonte: int = 12,
                         umbral_regulatorio: Optional[float] = None,
                         tipo_umbral: str = 'menor',
                         diagnostico: Optional[dict] = None,
                         usar_markov: bool = True,
                         combinar_mc_bootstrap: bool = True) -> ResultadoForecast:
        """
        Genera forecast probabilístico completo.
        
        Args:
            serie: Serie histórica completa
            pronostico_base: Pronóstico puntual del modelo base (Prophet, etc.)
            residuos: Residuos del modelo base
            horizonte: Meses hacia adelante
            umbral_regulatorio: Umbral para calcular P(cruce)
            tipo_umbral: 'menor' o 'mayor'
            diagnostico: Dict con 'tipo_serie' y 'nivel_caos'
            usar_markov: Si True, incluye probabilidades Markov
            combinar_mc_bootstrap: Si True, combina MC con Bootstrap
        
        Returns:
            ResultadoForecast con todo el análisis
        """
        valor_actual = serie.iloc[-1]
        fecha_inicio = serie.index[-1]
        
        # Generar trayectorias Monte Carlo
        trayectorias_mc = self.mc_forecaster.simular_trayectorias(
            pronostico_base, residuos, horizonte
        )
        
        # Opcionalmente combinar con Bootstrap
        if combinar_mc_bootstrap:
            trayectorias_boot = self.bootstrap_forecaster.generar_trayectorias(
                pronostico_base, residuos, horizonte
            )
            # Combinar (promedio ponderado hacia MC)
            trayectorias = 0.6 * trayectorias_mc + 0.4 * trayectorias_boot
        else:
            trayectorias = trayectorias_mc
        
        # Calcular intervalos
        intervalos = self.mc_forecaster.calcular_intervalos(trayectorias)
        
        # Probabilidades de dirección (desde MC)
        probs_direccion = self.prob_direccion.calcular_probabilidades(
            trayectorias, valor_actual
        )
        
        # Probabilidades Markov
        if usar_markov:
            self.markov.ajustar(serie)
            estado_actual = self.markov.obtener_estado_actual(serie)
            probs_markov = self.markov.predecir_probabilidades(estado_actual, horizonte)
            matriz_transicion = self.markov.matriz_transicion
        else:
            probs_markov = None
            matriz_transicion = None
        
        # Probabilidades de cruce de umbral
        if umbral_regulatorio is not None:
            probs_cruce = self.prob_direccion.probabilidad_cruce_umbral(
                trayectorias, umbral_regulatorio, tipo_umbral
            )
        else:
            probs_cruce = {}
        
        # Construir lista de pronósticos por paso
        pronosticos = []
        tipo_serie = diagnostico.get('tipo_serie', 'mixta') if diagnostico else 'mixta'
        nivel_caos = diagnostico.get('nivel_caos', 'medio') if diagnostico else 'medio'
        
        for h in range(1, horizonte + 1):
            idx = h - 1
            
            # Amplitud del intervalo para confianza
            amplitud_pct = (intervalos['p90'][idx] - intervalos['p10'][idx]) / intervalos['p50'][idx] * 100
            
            step = PronosticoStep(
                fecha=fecha_inicio + pd.DateOffset(months=h),
                horizonte=h,
                punto_estimado=intervalos['p50'][idx],
                intervalo_50=(intervalos['p25'][idx], intervalos['p75'][idx]),
                intervalo_80=(intervalos['p10'][idx], intervalos['p90'][idx]),
                intervalo_95=(intervalos['p2.5'][idx], intervalos['p97.5'][idx]),
                prob_sube=probs_direccion[h]['sube'],
                prob_baja=probs_direccion[h]['baja'],
                prob_estable=probs_direccion[h]['estable'],
                prob_cruce_umbral=probs_cruce.get(h),
                umbral_evaluado=umbral_regulatorio,
                indice_confianza=calcular_indice_confianza(
                    h, nivel_caos, amplitud_pct, tipo_serie
                ),
                prob_markov_sube=probs_markov[h]['sube'] if probs_markov else None,
                prob_markov_baja=probs_markov[h]['baja'] if probs_markov else None
            )
            pronosticos.append(step)
        
        # Métricas resumen
        metricas = {
            'volatilidad_promedio': np.mean(intervalos['std']),
            'prob_tendencia_alcista': np.mean([p.prob_sube for p in pronosticos]),
            'prob_tendencia_bajista': np.mean([p.prob_baja for p in pronosticos]),
            'confianza_promedio': np.mean([p.indice_confianza for p in pronosticos])
        }
        
        return ResultadoForecast(
            indicador=serie.name if hasattr(serie, 'name') else 'indicador',
            fecha_inicio=fecha_inicio,
            n_simulaciones=self.n_simulaciones,
            horizonte_total=horizonte,
            pronosticos=pronosticos,
            trayectorias_mc=trayectorias,
            matriz_transicion_markov=matriz_transicion,
            metricas_resumen=metricas
        )
    
    def resumen_a_dataframe(self, resultado: ResultadoForecast) -> pd.DataFrame:
        """Convierte resultado a DataFrame para fácil visualización"""
        data = []
        for p in resultado.pronosticos:
            row = {
                'Fecha': p.fecha.strftime('%Y-%m'),
                't+': p.horizonte,
                'Pronóstico': f"{p.punto_estimado:.2f}%",
                'Int. 80%': f"[{p.intervalo_80[0]:.1f}, {p.intervalo_80[1]:.1f}]",
                'P(↑)': f"{p.prob_sube:.0%}",
                'P(↓)': f"{p.prob_baja:.0%}",
                'P(→)': f"{p.prob_estable:.0%}",
                'Confianza': f"{p.indice_confianza:.0f}%"
            }
            
            if p.prob_cruce_umbral is not None:
                row['P(cruce)'] = f"{p.prob_cruce_umbral:.0%}"
            
            if p.prob_markov_sube is not None:
                row['Markov ↑'] = f"{p.prob_markov_sube:.0%}"
            
            data.append(row)
        
        return pd.DataFrame(data)


# =============================================================================
# EJEMPLO DE USO
# =============================================================================

if __name__ == "__main__":
    from etapa1_exploracion import crear_dataset_ejemplo
    
    print("="*70)
    print("ETAPA 3: FORECASTING PROBABILÍSTICO - DEMO")
    print("="*70)
    
    # Cargar datos
    df = crear_dataset_ejemplo()
    
    # Seleccionar un indicador
    indicador = 'liquidez_inmediata'
    serie = df[indicador]
    
    print(f"\nIndicador: {indicador}")
    print(f"Último valor: {serie.iloc[-1]:.2f}%")
    print(f"Observaciones: {len(serie)}")
    
    # Simular pronóstico base (en producción esto vendría de Prophet)
    # Aquí usamos una extrapolación simple como placeholder
    horizonte = 12
    tendencia = np.polyfit(range(len(serie)), serie.values, 1)
    pronostico_base = np.polyval(tendencia, range(len(serie), len(serie) + horizonte))
    
    # Residuos (en producción serían los residuos de Prophet)
    from scipy.signal import detrend
    residuos = detrend(serie.values)
    
    # Generar forecast
    forecaster = ForecastProbabilistico(n_simulaciones=1000, umbral_direccion_pct=1.0)
    
    resultado = forecaster.generar_forecast(
        serie=serie,
        pronostico_base=pronostico_base,
        residuos=residuos,
        horizonte=horizonte,
        umbral_regulatorio=15.0,  # Umbral mínimo de liquidez
        tipo_umbral='menor',
        diagnostico={'tipo_serie': 'mixta', 'nivel_caos': 'medio'},
        usar_markov=True
    )
    
    # Mostrar resultados
    print("\n" + "-"*70)
    print("RESULTADOS DEL FORECAST PROBABILÍSTICO")
    print("-"*70)
    
    df_resultado = forecaster.resumen_a_dataframe(resultado)
    print(df_resultado.to_string(index=False))
    
    # Métricas
    print("\n" + "-"*70)
    print("MÉTRICAS RESUMEN")
    print("-"*70)
    for key, value in resultado.metricas_resumen.items():
        print(f"  • {key}: {value:.2f}")
    
    # Matriz de transición Markov
    if resultado.matriz_transicion_markov is not None:
        print("\n" + "-"*70)
        print("MATRIZ DE TRANSICIÓN MARKOV")
        print("-"*70)
        print("         Baja    Estable  Sube")
        for i, estado in enumerate(['Baja', 'Estable', 'Sube']):
            probs = resultado.matriz_transicion_markov[i]
            print(f"{estado:8} {probs[0]:.2f}    {probs[1]:.2f}     {probs[2]:.2f}")