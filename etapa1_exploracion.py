"""
================================================================================
ETAPA 1: EXPLORACIÓN ORIENTADA A LA NATURALEZA DE LOS INDICADORES
================================================================================
Sistema de Forecasting Probabilístico para Indicadores Financieros
Banco Agromercantil de Guatemala

Objetivo: Explorar y caracterizar cada indicador según su categoría y comportamiento
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from dataclasses import dataclass
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN DE INDICADORES POR CATEGORÍA (según normativa SIB Guatemala)
# =============================================================================

INDICADORES_CONFIG = {
    'liquidez': {
        'indicadores': ['liquidez_inmediata', 'liquidez_mediata'],
        'descripcion': 'Capacidad de atender obligaciones depositarias',
        'direccion_favorable': 'mayor',  # Mayor es mejor
        'umbral_minimo_regulatorio': {
            'liquidez_inmediata': 15.0,  # Ejemplo - configurable
            'liquidez_mediata': 20.0     # Ejemplo - configurable
        }
    },
    'solvencia': {
        'indicadores': [
            'patrimonio_relacion_activos', 
            'patrimonio_relacion_creditos',
            'patrimonio_relación_captaciones',  # Nota: tiene tilde en el CSV
            'adecuacion_capital'
        ],
        'descripcion': 'Proporción de activos financiados con patrimonio',
        'direccion_favorable': 'mayor',
        'umbral_minimo_regulatorio': {
            'adecuacion_capital': 10.0  # Mínimo regulatorio típico
        }
    },
    'rentabilidad': {
        'indicadores': ['roe', 'roa', 'eficiencia_activos', 'eficiencia'],
        'descripcion': 'Rendimiento generado por activos y patrimonio',
        'direccion_favorable': 'mayor',  # Excepto eficiencia (gastos/margen)
        'notas': 'eficiencia: menor es mejor (gastos_admin/margen_operacional)'
    },
    'calidad_activos': {
        'indicadores': ['cartera_vencida_cartera_bruta', 'cartera_crediticia_riesgo'],
        'descripcion': 'Proporción de cartera vencida y cobertura',
        'direccion_favorable': {
            'cartera_vencida_cartera_bruta': 'menor',  # Menor morosidad es mejor
            'cartera_crediticia_riesgo': 'mayor'       # Mayor cobertura es mejor
        }
    }
}

# Umbrales regulatorios configurables (pueden ajustarse según normativa SIB)
UMBRALES_REGULATORIOS = {
    'liquidez_inmediata': {'minimo': 15.0, 'alerta': 17.0},
    'liquidez_mediata': {'minimo': 20.0, 'alerta': 25.0},
    'adecuacion_capital': {'minimo': 10.0, 'alerta': 11.0},
    'cartera_vencida_cartera_bruta': {'maximo': 3.0, 'alerta': 2.5},
    'patrimonio_relacion_activos': {'minimo': 8.0, 'alerta': 8.5}
}


@dataclass
class PerfilIndicador:
    """Perfil estadístico y comportamental de un indicador"""
    nombre: str
    categoria: str
    n_observaciones: int
    media: float
    mediana: float
    std: float
    cv: float  # Coeficiente de variación
    min_val: float
    max_val: float
    rango: float
    tendencia: str  # 'alcista', 'bajista', 'lateral'
    pendiente_tendencia: float
    volatilidad_clasificacion: str  # 'baja', 'media', 'alta'
    asimetria: float
    curtosis: float
    autocorrelacion_lag1: float
    estacionalidad_detectada: bool


def cargar_datos(filepath: str) -> pd.DataFrame:
    """Carga y prepara el dataset de indicadores"""
    df = pd.read_csv(filepath, parse_dates=['fecha'])
    df.set_index('fecha', inplace=True)
    df.sort_index(inplace=True)
    
    # Renombrar columnas para consistencia
    rename_map = {
        'patrimonio_relación_captaciones': 'patrimonio_relacion_captaciones'
    }
    df.rename(columns=rename_map, inplace=True)
    
    return df


def obtener_categoria(indicador: str) -> str:
    """Retorna la categoría a la que pertenece un indicador"""
    for categoria, config in INDICADORES_CONFIG.items():
        # Manejar variaciones en nombres
        indicadores_norm = [i.replace('ó', 'o') for i in config['indicadores']]
        if indicador in config['indicadores'] or indicador.replace('ó', 'o') in indicadores_norm:
            return categoria
    return 'otros'


def detectar_tendencia(serie: pd.Series) -> Tuple[str, float]:
    """Detecta tendencia lineal en la serie"""
    x = np.arange(len(serie))
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, serie.values)
    
    # Clasificar tendencia basado en significancia y magnitud
    if p_value < 0.05:
        if slope > 0.01:
            tendencia = 'alcista'
        elif slope < -0.01:
            tendencia = 'bajista'
        else:
            tendencia = 'lateral'
    else:
        tendencia = 'lateral'
    
    return tendencia, slope


def clasificar_volatilidad(cv: float) -> str:
    """Clasifica volatilidad basado en coeficiente de variación"""
    if cv < 0.05:
        return 'baja'
    elif cv < 0.15:
        return 'media'
    else:
        return 'alta'


def detectar_estacionalidad_simple(serie: pd.Series) -> bool:
    """Detección simple de estacionalidad (12 meses)"""
    if len(serie) < 24:
        return False
    
    # Autocorrelación en lag 12
    autocorr_12 = serie.autocorr(lag=12)
    return autocorr_12 > 0.3 if not np.isnan(autocorr_12) else False


def generar_perfil(serie: pd.Series, nombre: str) -> PerfilIndicador:
    """Genera perfil completo de un indicador"""
    categoria = obtener_categoria(nombre)
    tendencia, pendiente = detectar_tendencia(serie)
    cv = serie.std() / serie.mean() if serie.mean() != 0 else 0
    
    return PerfilIndicador(
        nombre=nombre,
        categoria=categoria,
        n_observaciones=len(serie),
        media=serie.mean(),
        mediana=serie.median(),
        std=serie.std(),
        cv=cv,
        min_val=serie.min(),
        max_val=serie.max(),
        rango=serie.max() - serie.min(),
        tendencia=tendencia,
        pendiente_tendencia=pendiente,
        volatilidad_clasificacion=clasificar_volatilidad(cv),
        asimetria=stats.skew(serie),
        curtosis=stats.kurtosis(serie),
        autocorrelacion_lag1=serie.autocorr(lag=1),
        estacionalidad_detectada=detectar_estacionalidad_simple(serie)
    )


def explorar_indicadores(df: pd.DataFrame) -> Dict[str, PerfilIndicador]:
    """Genera perfiles para todos los indicadores"""
    perfiles = {}
    
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            perfiles[col] = generar_perfil(df[col].dropna(), col)
    
    return perfiles


def resumen_por_categoria(perfiles: Dict[str, PerfilIndicador]) -> pd.DataFrame:
    """Genera resumen agrupado por categoría"""
    data = []
    for nombre, perfil in perfiles.items():
        data.append({
            'Indicador': nombre,
            'Categoría': perfil.categoria,
            'Media': f"{perfil.media:.2f}%",
            'CV': f"{perfil.cv:.2%}",
            'Volatilidad': perfil.volatilidad_clasificacion,
            'Tendencia': perfil.tendencia,
            'Autocorr(1)': f"{perfil.autocorrelacion_lag1:.2f}",
            'Estacional': '✓' if perfil.estacionalidad_detectada else '✗'
        })
    
    return pd.DataFrame(data).sort_values(['Categoría', 'Indicador'])


def visualizar_por_categoria(df: pd.DataFrame, perfiles: Dict[str, PerfilIndicador], 
                             output_path: str = None):
    """Visualización de indicadores agrupados por categoría"""
    categorias = ['liquidez', 'solvencia', 'rentabilidad', 'calidad_activos']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colores = {
        'liquidez': ['#2E86AB', '#A23B72'],
        'solvencia': ['#1B4332', '#40916C', '#74C69D', '#95D5B2'],
        'rentabilidad': ['#9B2226', '#AE2012', '#BB3E03', '#CA6702'],
        'calidad_activos': ['#3D405B', '#81B29A']
    }
    
    for idx, categoria in enumerate(categorias):
        ax = axes[idx]
        config = INDICADORES_CONFIG.get(categoria, {})
        indicadores = config.get('indicadores', [])
        
        for i, ind in enumerate(indicadores):
            # Buscar el indicador en el dataframe (manejar variaciones de nombre)
            col_match = None
            for col in df.columns:
                if ind.replace('ó', 'o') in col.replace('ó', 'o'):
                    col_match = col
                    break
            
            if col_match and col_match in df.columns:
                color = colores[categoria][i % len(colores[categoria])]
                ax.plot(df.index, df[col_match], label=col_match, color=color, linewidth=1.5)
        
        ax.set_title(f'{categoria.upper()}', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Fecha')
        ax.set_ylabel('Valor (%)')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Gráfico guardado en: {output_path}")
    
    plt.show()
    return fig


def analisis_umbrales_regulatorios(df: pd.DataFrame) -> pd.DataFrame:
    """Analiza proximidad a umbrales regulatorios"""
    resultados = []
    
    for indicador, umbrales in UMBRALES_REGULATORIOS.items():
        if indicador not in df.columns:
            continue
        
        serie = df[indicador]
        ultimo_valor = serie.iloc[-1]
        
        if 'minimo' in umbrales:
            distancia_umbral = ultimo_valor - umbrales['minimo']
            pct_sobre_minimo = (ultimo_valor / umbrales['minimo'] - 1) * 100
            estado = 'OK' if ultimo_valor > umbrales.get('alerta', umbrales['minimo']) else 'ALERTA'
        else:  # 'maximo' para indicadores donde menor es mejor
            distancia_umbral = umbrales['maximo'] - ultimo_valor
            pct_sobre_minimo = (1 - ultimo_valor / umbrales['maximo']) * 100
            estado = 'OK' if ultimo_valor < umbrales.get('alerta', umbrales['maximo']) else 'ALERTA'
        
        resultados.append({
            'Indicador': indicador,
            'Último Valor': f"{ultimo_valor:.2f}%",
            'Umbral': f"{umbrales.get('minimo', umbrales.get('maximo')):.1f}%",
            'Distancia': f"{distancia_umbral:+.2f}pp",
            'Margen': f"{pct_sobre_minimo:.1f}%",
            'Estado': estado
        })
    
    return pd.DataFrame(resultados)


def main():
    """Función principal de exploración"""
    print("="*70)
    print("ETAPA 1: EXPLORACIÓN DE INDICADORES FINANCIEROS")
    print("="*70)
    
    # Cargar datos
    # Ajusta esta ruta según donde tengas el archivo
    filepath = 'indicadores_bam.csv'
    
    try:
        df = cargar_datos(filepath)
        print(f"\n✓ Datos cargados: {len(df)} observaciones")
        print(f"  Período: {df.index.min().strftime('%Y-%m')} a {df.index.max().strftime('%Y-%m')}")
        print(f"  Indicadores: {len(df.columns)}")
    except FileNotFoundError:
        print(f"\n⚠ Archivo no encontrado: {filepath}")
        print("  Creando dataset de ejemplo con los datos proporcionados...")
        df = crear_dataset_ejemplo()
    
    # Generar perfiles
    print("\n" + "-"*70)
    print("PERFILES DE INDICADORES")
    print("-"*70)
    
    perfiles = explorar_indicadores(df)
    resumen = resumen_por_categoria(perfiles)
    print(resumen.to_string(index=False))
    
    # Análisis de umbrales
    print("\n" + "-"*70)
    print("PROXIMIDAD A UMBRALES REGULATORIOS")
    print("-"*70)
    
    analisis_umbrales = analisis_umbrales_regulatorios(df)
    print(analisis_umbrales.to_string(index=False))
    
    # Visualización
    print("\n" + "-"*70)
    print("GENERANDO VISUALIZACIÓN POR CATEGORÍAS...")
    print("-"*70)
    
    visualizar_por_categoria(df, perfiles, 'indicadores_por_categoria.png')
    
    return df, perfiles


def crear_dataset_ejemplo() -> pd.DataFrame:
    """Crea dataset con los datos de ejemplo proporcionados"""
    data = """fecha,adecuacion_capital,cartera_vencida_cartera_bruta,cartera_crediticia_riesgo,eficiencia,eficiencia_activos,liquidez_inmediata,liquidez_mediata,patrimonio_relacion_activos,patrimonio_relacion_creditos,patrimonio_relacion_captaciones,roa,roe
2018-01-01,13.55,2.16,104.23,72.49,3.11,16.56,27.84,9.59,13.33,13.81,1.43,15.07
2018-02-01,12.84,2.16,104.32,72.58,3.12,16.24,26.78,9.09,12.51,13.11,1.42,15.05
2018-03-01,12.97,2.26,102.46,72.83,3.13,15.11,25.59,9.18,12.35,13.45,1.41,14.97
2018-04-01,12.67,2.05,109.98,73.28,3.13,16.25,25.57,9.02,12.18,13.03,1.39,14.79
2018-05-01,12.45,2.08,107.54,72.45,3.12,16.73,26.26,8.9,12.13,12.84,1.44,15.43
2018-06-01,12.69,2.17,106.06,72.79,3.12,18.33,28.07,8.9,12.36,12.99,1.42,15.23
2018-07-01,12.29,2.25,102.2,73.75,3.15,15.92,27.84,8.88,12.32,12.84,1.35,14.59
2018-08-01,12.19,2.24,103.42,74.34,3.17,17.59,27.86,8.8,12.23,12.95,1.32,14.34
2018-09-01,12.4,2.4,102.23,76.81,3.18,18.3,29.28,8.72,12.33,12.87,1.18,12.91
2018-10-01,12.05,2.38,102.45,77.54,3.19,16.95,27.73,8.73,12.11,12.65,1.1,12.17
2018-11-01,12.18,2.36,102.87,84.08,3.18,17.91,27.41,8.7,12.02,12.62,0.78,8.67
2018-12-01,12.27,2.29,105.03,84.69,3.19,17.93,27.24,8.74,12.01,12.67,0.72,8.02
2019-01-01,11.75,2.41,102.32,85.35,3.16,18.5,27.15,8.67,11.91,12.53,0.68,7.65"""
    
    from io import StringIO
    df = pd.read_csv(StringIO(data), parse_dates=['fecha'])
    df.set_index('fecha', inplace=True)
    return df


if __name__ == "__main__":
    df, perfiles = main()