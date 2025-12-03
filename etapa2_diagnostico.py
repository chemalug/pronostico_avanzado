"""
================================================================================
ETAPA 2: MÓDULO DE DIAGNÓSTICO DE SERIES
================================================================================
Diagnóstico conciso para clasificar series como:
- Estacionaria / No estacionaria
- Nivel de caos (usando Lyapunov simplificado)
- Predictibilidad estimada
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from dataclasses import dataclass
from typing import Tuple, Optional
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


class TipoSerie(Enum):
    ESTABLE = "estable"
    CAOTICA = "caotica"
    MIXTA = "mixta"


@dataclass
class DiagnosticoSerie:
    """Resultado del diagnóstico de una serie"""
    nombre: str
    es_estacionaria: bool
    adf_pvalue: float
    kpss_pvalue: float
    lyapunov_estimado: float
    nivel_caos: str  # 'bajo', 'medio', 'alto'
    tipo_serie: TipoSerie
    predictibilidad: str  # 'alta', 'media', 'baja'
    horizonte_confiable: int  # Meses hacia adelante con predicción confiable
    recomendacion_modelo: str


def test_estacionariedad(serie: pd.Series) -> Tuple[bool, float, float]:
    """
    Test combinado ADF + KPSS para determinar estacionariedad
    
    Returns:
        (es_estacionaria, adf_pvalue, kpss_pvalue)
    """
    # ADF: H0 = tiene raíz unitaria (no estacionaria)
    adf_result = adfuller(serie.dropna(), autolag='AIC')
    adf_pvalue = adf_result[1]
    
    # KPSS: H0 = es estacionaria
    try:
        kpss_result = kpss(serie.dropna(), regression='c', nlags='auto')
        kpss_pvalue = kpss_result[1]
    except:
        kpss_pvalue = 0.05  # Default si falla
    
    # Decisión combinada:
    # Estacionaria si: ADF rechaza H0 (p<0.05) Y KPSS no rechaza H0 (p>0.05)
    es_estacionaria = (adf_pvalue < 0.05) and (kpss_pvalue > 0.05)
    
    return es_estacionaria, adf_pvalue, kpss_pvalue


def estimar_lyapunov_simplificado(serie: pd.Series, embedding_dim: int = 3) -> float:
    """
    Estimación simplificada del exponente de Lyapunov usando 
    divergencia de trayectorias cercanas.
    
    Para análisis completo de caos, usar nolds o tu implementación existente.
    
    Returns:
        Estimación del exponente de Lyapunov (>0 indica caos)
    """
    data = serie.dropna().values
    n = len(data)
    
    if n < 50:
        return 0.0  # Insuficientes datos
    
    # Normalizar
    data = (data - np.mean(data)) / np.std(data)
    
    # Embedding simple
    if n < embedding_dim * 10:
        embedding_dim = max(2, n // 10)
    
    # Crear vectores de estado
    m = n - embedding_dim + 1
    states = np.array([data[i:i+embedding_dim] for i in range(m)])
    
    # Calcular divergencia promedio de vecinos cercanos
    divergencias = []
    n_samples = min(100, m // 2)
    
    for _ in range(n_samples):
        i = np.random.randint(0, m - 10)
        
        # Encontrar vecino más cercano (excluyendo vecinos temporales)
        distances = np.linalg.norm(states - states[i], axis=1)
        distances[max(0, i-5):min(m, i+5)] = np.inf  # Excluir vecinos temporales
        
        j = np.argmin(distances)
        d0 = distances[j]
        
        if d0 > 0 and i + 5 < m and j + 5 < m:
            # Medir divergencia después de 5 pasos
            d5 = np.linalg.norm(states[i + 5] - states[j + 5])
            if d5 > 0 and d0 > 0:
                divergencias.append(np.log(d5 / d0) / 5)
    
    if divergencias:
        return np.median(divergencias)
    return 0.0


def clasificar_caos(lyapunov: float) -> str:
    """Clasifica nivel de caos basado en exponente de Lyapunov"""
    if lyapunov < 0.02:
        return 'bajo'
    elif lyapunov < 0.1:
        return 'medio'
    else:
        return 'alto'


def determinar_tipo_serie(es_estacionaria: bool, nivel_caos: str) -> TipoSerie:
    """Determina tipo de serie combinando estacionariedad y caos"""
    if es_estacionaria and nivel_caos == 'bajo':
        return TipoSerie.ESTABLE
    elif not es_estacionaria and nivel_caos in ['medio', 'alto']:
        return TipoSerie.CAOTICA
    else:
        return TipoSerie.MIXTA


def estimar_horizonte_confiable(tipo_serie: TipoSerie, nivel_caos: str, 
                                 autocorr_decay: float) -> int:
    """
    Estima horizonte de predicción confiable en meses.
    
    Basado en:
    - Tipo de serie
    - Nivel de caos
    - Velocidad de decaimiento de autocorrelación
    """
    # Base por tipo de serie
    base = {
        TipoSerie.ESTABLE: 12,
        TipoSerie.MIXTA: 6,
        TipoSerie.CAOTICA: 3
    }[tipo_serie]
    
    # Ajuste por nivel de caos
    ajuste_caos = {
        'bajo': 1.0,
        'medio': 0.7,
        'alto': 0.4
    }[nivel_caos]
    
    # Ajuste por autocorrelación (si decae rápido, horizonte menor)
    ajuste_autocorr = min(1.0, max(0.5, autocorr_decay + 0.5))
    
    horizonte = int(base * ajuste_caos * ajuste_autocorr)
    return max(1, min(18, horizonte))  # Entre 1 y 18 meses


def recomendar_modelo(tipo_serie: TipoSerie, es_estacionaria: bool) -> str:
    """Recomienda enfoque de modelado según diagnóstico"""
    if tipo_serie == TipoSerie.ESTABLE:
        return "Prophet/ARIMA + MC moderado (500 sims)"
    elif tipo_serie == TipoSerie.CAOTICA:
        return "Prophet + MC intensivo (2000 sims) + Markov"
    else:  # MIXTA
        return "Prophet + Bootstrap residuos + MC (1000 sims)"


def diagnosticar_serie(serie: pd.Series, nombre: str) -> DiagnosticoSerie:
    """
    Ejecuta diagnóstico completo de una serie.
    
    Returns:
        DiagnosticoSerie con todos los resultados
    """
    # Tests de estacionariedad
    es_estacionaria, adf_p, kpss_p = test_estacionariedad(serie)
    
    # Estimación de caos
    lyapunov = estimar_lyapunov_simplificado(serie)
    nivel_caos = clasificar_caos(lyapunov)
    
    # Tipo de serie
    tipo_serie = determinar_tipo_serie(es_estacionaria, nivel_caos)
    
    # Autocorrelación para horizonte
    autocorr_lag1 = serie.autocorr(lag=1) if len(serie) > 1 else 0
    
    # Horizonte confiable
    horizonte = estimar_horizonte_confiable(tipo_serie, nivel_caos, autocorr_lag1)
    
    # Predictibilidad
    if tipo_serie == TipoSerie.ESTABLE:
        predictibilidad = 'alta'
    elif tipo_serie == TipoSerie.CAOTICA and nivel_caos == 'alto':
        predictibilidad = 'baja'
    else:
        predictibilidad = 'media'
    
    # Recomendación
    recomendacion = recomendar_modelo(tipo_serie, es_estacionaria)
    
    return DiagnosticoSerie(
        nombre=nombre,
        es_estacionaria=es_estacionaria,
        adf_pvalue=adf_p,
        kpss_pvalue=kpss_p,
        lyapunov_estimado=lyapunov,
        nivel_caos=nivel_caos,
        tipo_serie=tipo_serie,
        predictibilidad=predictibilidad,
        horizonte_confiable=horizonte,
        recomendacion_modelo=recomendacion
    )


def diagnosticar_todos(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnostica todas las series en el DataFrame"""
    resultados = []
    
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            diag = diagnosticar_serie(df[col].dropna(), col)
            resultados.append({
                'Indicador': diag.nombre,
                'Estacionaria': '✓' if diag.es_estacionaria else '✗',
                'ADF p-val': f"{diag.adf_pvalue:.3f}",
                'Lyapunov': f"{diag.lyapunov_estimado:.3f}",
                'Caos': diag.nivel_caos,
                'Tipo': diag.tipo_serie.value,
                'Predictib.': diag.predictibilidad,
                'Horizonte': f"{diag.horizonte_confiable}m",
                'Modelo Sugerido': diag.recomendacion_modelo
            })
    
    return pd.DataFrame(resultados)


# =============================================================================
# EJEMPLO DE USO
# =============================================================================

if __name__ == "__main__":
    from etapa1_exploracion import cargar_datos, crear_dataset_ejemplo
    
    print("="*70)
    print("ETAPA 2: DIAGNÓSTICO DE SERIES")
    print("="*70)
    
    # Cargar datos
    try:
        df = cargar_datos('indicadores_bam.csv')
    except:
        df = crear_dataset_ejemplo()
    
    # Diagnosticar
    diagnosticos = diagnosticar_todos(df)
    
    print("\nRESULTADOS DEL DIAGNÓSTICO:")
    print("-"*70)
    print(diagnosticos.to_string(index=False))
    
    # Resumen
    print("\n" + "-"*70)
    print("RESUMEN:")
    tipos_count = diagnosticos['Tipo'].value_counts()
    for tipo, count in tipos_count.items():
        print(f"  • Series {tipo}: {count}")