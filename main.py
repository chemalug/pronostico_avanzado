"""
================================================================================
FORECASTING PROBABILÍSTICO - SCRIPT INTEGRADOR
================================================================================
Sistema completo para pronósticos probabilísticos de indicadores financieros

Integra:
- Etapa 1: Exploración y clasificación de indicadores
- Etapa 2: Diagnóstico de series (estacionariedad, caos)
- Etapa 3: Forecasting probabilístico (MC + Bootstrap + Markov)
- Etapa 4: Visualización y reportes

Autor: Generado para Banco Agromercantil de Guatemala
Fecha: 2025
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Importar módulos del sistema
from etapa1_exploracion import (
    cargar_datos, explorar_indicadores, resumen_por_categoria,
    analisis_umbrales_regulatorios, UMBRALES_REGULATORIOS, INDICADORES_CONFIG
)
from etapa2_diagnostico import diagnosticar_serie, diagnosticar_todos, DiagnosticoSerie
from etapa3_forecast_probabilistico import (
    ForecastProbabilistico, ResultadoForecast
)
from etapa4_visualizacion import (
    plot_fanplot, plot_probabilidades_direccion, generar_dashboard_completo,
    generar_reporte_texto, plot_trayectorias_mc
)


@dataclass
class ConfiguracionForecast:
    """Configuración para el proceso de forecasting"""
    horizonte: int = 12
    n_simulaciones: int = 1000
    umbral_direccion_pct: float = 1.0
    usar_markov: bool = True
    combinar_mc_bootstrap: bool = True
    generar_visualizaciones: bool = True
    guardar_reportes: bool = True
    directorio_output: str = './output'


class SistemaForecastProbabilistico:
    """
    Sistema completo de forecasting probabilístico.
    
    Uso típico:
    -----------
    sistema = SistemaForecastProbabilistico()
    sistema.cargar_datos('indicadores.csv')
    resultado = sistema.pronosticar('liquidez_inmediata', horizonte=12)
    sistema.generar_reporte(resultado)
    """
    
    def __init__(self, config: Optional[ConfiguracionForecast] = None):
        self.config = config or ConfiguracionForecast()
        self.df: Optional[pd.DataFrame] = None
        self.perfiles: Dict = {}
        self.diagnosticos: Dict[str, DiagnosticoSerie] = {}
        self.forecaster = ForecastProbabilistico(
            n_simulaciones=self.config.n_simulaciones,
            umbral_direccion_pct=self.config.umbral_direccion_pct
        )
    
    def cargar_datos(self, filepath: str) -> 'SistemaForecastProbabilistico':
        """Carga y prepara los datos"""
        self.df = cargar_datos(filepath)
        print(f"✓ Datos cargados: {len(self.df)} observaciones")
        print(f"  Período: {self.df.index.min().strftime('%Y-%m')} a {self.df.index.max().strftime('%Y-%m')}")
        return self
    
    def explorar(self) -> pd.DataFrame:
        """Ejecuta exploración inicial de todos los indicadores"""
        if self.df is None:
            raise ValueError("Primero debe cargar datos con .cargar_datos()")
        
        self.perfiles = explorar_indicadores(self.df)
        return resumen_por_categoria(self.perfiles)
    
    def diagnosticar(self, indicador: Optional[str] = None) -> pd.DataFrame:
        """
        Ejecuta diagnóstico de series.
        Si indicador es None, diagnostica todos.
        """
        if self.df is None:
            raise ValueError("Primero debe cargar datos con .cargar_datos()")
        
        if indicador:
            self.diagnosticos[indicador] = diagnosticar_serie(
                self.df[indicador].dropna(), indicador
            )
            return pd.DataFrame([{
                'Indicador': self.diagnosticos[indicador].nombre,
                'Tipo': self.diagnosticos[indicador].tipo_serie.value,
                'Caos': self.diagnosticos[indicador].nivel_caos,
                'Horizonte sugerido': f"{self.diagnosticos[indicador].horizonte_confiable}m"
            }])
        else:
            df_diag = diagnosticar_todos(self.df)
            # Guardar diagnósticos individuales
            for col in self.df.columns:
                if self.df[col].dtype in ['float64', 'int64']:
                    self.diagnosticos[col] = diagnosticar_serie(
                        self.df[col].dropna(), col
                    )
            return df_diag
    
    def pronosticar(self,
                    indicador: str,
                    pronostico_base: np.ndarray,
                    residuos: np.ndarray,
                    horizonte: Optional[int] = None,
                    umbral_regulatorio: Optional[float] = None,
                    tipo_umbral: str = 'menor') -> ResultadoForecast:
        """
        Genera pronóstico probabilístico para un indicador.
        
        Args:
            indicador: Nombre del indicador
            pronostico_base: Pronóstico puntual de tu modelo (Prophet, ARIMA, etc.)
            residuos: Residuos de tu modelo
            horizonte: Meses hacia adelante (default: config.horizonte)
            umbral_regulatorio: Umbral para calcular P(cruce)
            tipo_umbral: 'menor' o 'mayor'
        
        Returns:
            ResultadoForecast con todo el análisis
        """
        if self.df is None:
            raise ValueError("Primero debe cargar datos con .cargar_datos()")
        
        serie = self.df[indicador]
        horizonte = horizonte or self.config.horizonte
        
        # Obtener diagnóstico si existe
        diagnostico = None
        if indicador in self.diagnosticos:
            diag = self.diagnosticos[indicador]
            diagnostico = {
                'tipo_serie': diag.tipo_serie.value,
                'nivel_caos': diag.nivel_caos
            }
        
        # Si no se especifica umbral, buscar en configuración
        if umbral_regulatorio is None and indicador in UMBRALES_REGULATORIOS:
            umbral_regulatorio = UMBRALES_REGULATORIOS[indicador].get('minimo')
            if umbral_regulatorio is None:
                umbral_regulatorio = UMBRALES_REGULATORIOS[indicador].get('maximo')
                tipo_umbral = 'mayor'
        
        resultado = self.forecaster.generar_forecast(
            serie=serie,
            pronostico_base=pronostico_base,
            residuos=residuos,
            horizonte=horizonte,
            umbral_regulatorio=umbral_regulatorio,
            tipo_umbral=tipo_umbral,
            diagnostico=diagnostico,
            usar_markov=self.config.usar_markov,
            combinar_mc_bootstrap=self.config.combinar_mc_bootstrap
        )
        
        return resultado
    
    def generar_visualizaciones(self,
                                 indicador: str,
                                 resultado: ResultadoForecast,
                                 umbral: Optional[float] = None,
                                 prefix: str = '') -> Dict[str, str]:
        """Genera todas las visualizaciones para un indicador"""
        serie = self.df[indicador]
        paths = {}
        
        # Fanplot
        path_fanplot = f"{self.config.directorio_output}/{prefix}fanplot_{indicador}.png"
        plot_fanplot(serie, resultado, umbral, guardar_path=path_fanplot)
        paths['fanplot'] = path_fanplot
        
        # Probabilidades
        path_probs = f"{self.config.directorio_output}/{prefix}probabilidades_{indicador}.png"
        plot_probabilidades_direccion(resultado, guardar_path=path_probs)
        paths['probabilidades'] = path_probs
        
        # Dashboard
        path_dashboard = f"{self.config.directorio_output}/{prefix}dashboard_{indicador}.png"
        generar_dashboard_completo(serie, resultado, umbral, guardar_path=path_dashboard)
        paths['dashboard'] = path_dashboard
        
        # Trayectorias MC
        path_trayectorias = f"{self.config.directorio_output}/{prefix}trayectorias_{indicador}.png"
        plot_trayectorias_mc(resultado, serie, guardar_path=path_trayectorias)
        paths['trayectorias'] = path_trayectorias
        
        return paths
    
    def generar_reporte(self, resultado: ResultadoForecast) -> str:
        """Genera reporte en texto"""
        return generar_reporte_texto(resultado)


# =============================================================================
# EJEMPLO DE INTEGRACIÓN CON PROPHET
# =============================================================================

def ejemplo_con_prophet():
    """
    Ejemplo de cómo integrar el sistema con Prophet.
    
    Este es el flujo que Chema usaría en producción.
    """
    from prophet import Prophet
    
    print("="*70)
    print("EJEMPLO: INTEGRACIÓN CON PROPHET")
    print("="*70)
    
    # 1. Cargar datos
    # En producción: df = pd.read_csv('indicadores_bam.csv')
    from etapa1_exploracion import crear_dataset_ejemplo
    df = crear_dataset_ejemplo()
    
    # 2. Seleccionar indicador
    indicador = 'liquidez_inmediata'
    serie = df[indicador]
    
    # 3. Preparar datos para Prophet
    df_prophet = pd.DataFrame({
        'ds': serie.index,
        'y': serie.values
    })
    
    # 4. Ajustar Prophet (configuración básica - ajusta según tu experiencia)
    print(f"\n[1/4] Ajustando Prophet para {indicador}...")
    modelo = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05
    )
    modelo.fit(df_prophet)
    
    # 5. Generar pronóstico base
    horizonte = 12
    future = modelo.make_future_dataframe(periods=horizonte, freq='MS')
    forecast = modelo.predict(future)
    
    # Extraer pronóstico puntual para horizonte futuro
    pronostico_base = forecast['yhat'].values[-horizonte:]
    
    # Extraer residuos históricos
    fitted = forecast['yhat'].values[:len(serie)]
    residuos = serie.values - fitted
    
    print(f"   ✓ Pronóstico base generado")
    print(f"   ✓ Residuos calculados (std={np.std(residuos):.3f})")
    
    # 6. Configurar sistema probabilístico
    print("\n[2/4] Configurando sistema probabilístico...")
    config = ConfiguracionForecast(
        horizonte=horizonte,
        n_simulaciones=1000,
        umbral_direccion_pct=1.0,
        usar_markov=True,
        combinar_mc_bootstrap=True
    )
    
    sistema = SistemaForecastProbabilistico(config)
    sistema.df = df  # Asignar directamente ya que tenemos los datos
    
    # 7. Diagnosticar serie
    print("\n[3/4] Diagnosticando serie...")
    diag = sistema.diagnosticar(indicador)
    print(diag.to_string(index=False))
    
    # 8. Generar forecast probabilístico
    print("\n[4/4] Generando forecast probabilístico...")
    resultado = sistema.pronosticar(
        indicador=indicador,
        pronostico_base=pronostico_base,
        residuos=residuos,
        horizonte=horizonte,
        umbral_regulatorio=15.0,  # Umbral mínimo de liquidez
        tipo_umbral='menor'
    )
    
    # 9. Mostrar resultados
    print("\n" + "="*70)
    print("RESULTADOS")
    print("="*70)
    
    df_resultado = sistema.forecaster.resumen_a_dataframe(resultado)
    print(df_resultado.to_string(index=False))
    
    # 10. Reporte
    print(sistema.generar_reporte(resultado))
    
    return resultado


def ejemplo_sin_prophet():
    """
    Ejemplo usando extrapolación simple (para testing sin Prophet).
    """
    from scipy.signal import detrend
    
    print("="*70)
    print("EJEMPLO: SIN PROPHET (para testing)")
    print("="*70)
    
    # Cargar datos de ejemplo
    from etapa1_exploracion import crear_dataset_ejemplo
    df = crear_dataset_ejemplo()
    
    indicador = 'liquidez_inmediata'
    serie = df[indicador]
    
    # Pronóstico base simple (regresión lineal)
    horizonte = 12
    x = np.arange(len(serie))
    tendencia = np.polyfit(x, serie.values, 1)
    pronostico_base = np.polyval(tendencia, range(len(serie), len(serie) + horizonte))
    
    # Residuos
    fitted = np.polyval(tendencia, x)
    residuos = serie.values - fitted
    
    # Configurar y ejecutar
    config = ConfiguracionForecast(
        horizonte=horizonte,
        n_simulaciones=1000
    )
    
    sistema = SistemaForecastProbabilistico(config)
    sistema.df = df
    sistema.diagnosticar(indicador)
    
    resultado = sistema.pronosticar(
        indicador=indicador,
        pronostico_base=pronostico_base,
        residuos=residuos,
        umbral_regulatorio=15.0
    )
    
    # Mostrar
    print("\nRESULTADOS:")
    print("-"*70)
    df_resultado = sistema.forecaster.resumen_a_dataframe(resultado)
    print(df_resultado.to_string(index=False))
    
    print(sistema.generar_reporte(resultado))
    
    return resultado


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    import sys
    import os
    
    # Crear directorio de output si no existe
    os.makedirs('./output', exist_ok=True)
    
    print("\n" + "="*70)
    print("SISTEMA DE FORECASTING PROBABILÍSTICO")
    print("Banco Agromercantil de Guatemala")
    print("="*70)
    
    # Detectar si Prophet está instalado
    try:
        from prophet import Prophet
        print("\n✓ Prophet detectado - ejecutando ejemplo completo")
        resultado = ejemplo_con_prophet()
    except ImportError:
        print("\n⚠ Prophet no instalado - ejecutando ejemplo simplificado")
        print("  Para instalar Prophet: pip install prophet")
        resultado = ejemplo_sin_prophet()
    
    print("\n" + "="*70)
    print("✓ Proceso completado exitosamente")
    print("="*70)