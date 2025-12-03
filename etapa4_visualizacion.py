"""
================================================================================
ETAPA 4: VISUALIZACIÓN Y OUTPUT CONSOLIDADO
================================================================================
Genera visualizaciones profesionales y reportes para:
- Fanplot con intervalos de predicción
- Probabilidades de dirección
- Dashboard de indicador
- Comparación Monte Carlo vs Markov
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from typing import Optional, List, Dict
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Importar clases de etapas anteriores
try:
    from etapa3_forecast_probabilistico import ResultadoForecast, PronosticoStep
except ImportError:
    pass  # Se usará cuando se ejecute como módulo


# Configuración de estilo
plt.style.use('seaborn-v0_8-whitegrid')
COLORES = {
    'historico': '#2C3E50',
    'pronostico': '#E74C3C',
    'intervalo_50': '#F1948A',
    'intervalo_80': '#FADBD8',
    'intervalo_95': '#FDEDEC',
    'sube': '#27AE60',
    'baja': '#E74C3C',
    'estable': '#F39C12',
    'umbral': '#8E44AD',
    'confianza': '#3498DB'
}


def plot_fanplot(serie_historica: pd.Series,
                 resultado: 'ResultadoForecast',
                 umbral: Optional[float] = None,
                 titulo: Optional[str] = None,
                 figsize: tuple = (14, 7),
                 guardar_path: Optional[str] = None) -> plt.Figure:
    """
    Genera un fanplot profesional con:
    - Serie histórica
    - Pronóstico puntual
    - Intervalos de predicción (50%, 80%, 95%)
    - Umbral regulatorio (opcional)
    
    Args:
        serie_historica: Serie con índice datetime
        resultado: ResultadoForecast del módulo de forecast
        umbral: Línea de umbral regulatorio
        titulo: Título del gráfico
        figsize: Tamaño de figura
        guardar_path: Ruta para guardar (opcional)
    
    Returns:
        Figure de matplotlib
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Datos históricos
    ax.plot(serie_historica.index, serie_historica.values,
            color=COLORES['historico'], linewidth=2, label='Histórico')
    
    # Preparar fechas y valores de pronóstico
    fechas_forecast = [p.fecha for p in resultado.pronosticos]
    valores_forecast = [p.punto_estimado for p in resultado.pronosticos]
    
    # Intervalos
    int_95_lower = [p.intervalo_95[0] for p in resultado.pronosticos]
    int_95_upper = [p.intervalo_95[1] for p in resultado.pronosticos]
    int_80_lower = [p.intervalo_80[0] for p in resultado.pronosticos]
    int_80_upper = [p.intervalo_80[1] for p in resultado.pronosticos]
    int_50_lower = [p.intervalo_50[0] for p in resultado.pronosticos]
    int_50_upper = [p.intervalo_50[1] for p in resultado.pronosticos]
    
    # Conectar histórico con pronóstico
    fecha_conexion = serie_historica.index[-1]
    valor_conexion = serie_historica.iloc[-1]
    
    fechas_plot = [fecha_conexion] + fechas_forecast
    valores_plot = [valor_conexion] + valores_forecast
    int_95_l = [valor_conexion] + int_95_lower
    int_95_u = [valor_conexion] + int_95_upper
    int_80_l = [valor_conexion] + int_80_lower
    int_80_u = [valor_conexion] + int_80_upper
    int_50_l = [valor_conexion] + int_50_lower
    int_50_u = [valor_conexion] + int_50_upper
    
    # Plotear intervalos (del más ancho al más estrecho)
    ax.fill_between(fechas_plot, int_95_l, int_95_u,
                    color=COLORES['intervalo_95'], alpha=0.8, label='Int. 95%')
    ax.fill_between(fechas_plot, int_80_l, int_80_u,
                    color=COLORES['intervalo_80'], alpha=0.8, label='Int. 80%')
    ax.fill_between(fechas_plot, int_50_l, int_50_u,
                    color=COLORES['intervalo_50'], alpha=0.8, label='Int. 50%')
    
    # Línea de pronóstico
    ax.plot(fechas_plot, valores_plot,
            color=COLORES['pronostico'], linewidth=2, linestyle='--',
            marker='o', markersize=4, label='Pronóstico')
    
    # Umbral regulatorio
    if umbral is not None:
        ax.axhline(y=umbral, color=COLORES['umbral'], linestyle=':',
                   linewidth=2, label=f'Umbral ({umbral}%)')
    
    # Línea vertical separando histórico de pronóstico
    ax.axvline(x=fecha_conexion, color='gray', linestyle='--', alpha=0.5)
    
    # Formato
    ax.set_xlabel('Fecha', fontsize=11)
    ax.set_ylabel('Valor (%)', fontsize=11)
    ax.set_title(titulo or f'Pronóstico Probabilístico: {resultado.indicador}',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Ajustar límites del eje Y
    all_values = list(serie_historica.values) + int_95_l + int_95_u
    y_min = min(all_values) * 0.95
    y_max = max(all_values) * 1.05
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    
    if guardar_path:
        fig.savefig(guardar_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"✓ Fanplot guardado en: {guardar_path}")
    
    return fig


def plot_probabilidades_direccion(resultado: 'ResultadoForecast',
                                   incluir_markov: bool = True,
                                   figsize: tuple = (12, 5),
                                   guardar_path: Optional[str] = None) -> plt.Figure:
    """
    Visualiza probabilidades de dirección por horizonte.
    
    Muestra:
    - Barras apiladas con P(sube), P(estable), P(baja)
    - Comparación con probabilidades Markov (opcional)
    """
    pronosticos = resultado.pronosticos
    horizontes = [p.horizonte for p in pronosticos]
    
    if incluir_markov and pronosticos[0].prob_markov_sube is not None:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        ax1, ax2 = axes
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(figsize[0]//2, figsize[1]))
        ax2 = None
    
    # Datos Monte Carlo
    p_sube = [p.prob_sube for p in pronosticos]
    p_estable = [p.prob_estable for p in pronosticos]
    p_baja = [p.prob_baja for p in pronosticos]
    
    # Gráfico de barras apiladas - Monte Carlo
    width = 0.7
    ax1.bar(horizontes, p_baja, width, label='Baja', color=COLORES['baja'])
    ax1.bar(horizontes, p_estable, width, bottom=p_baja,
            label='Estable', color=COLORES['estable'])
    ax1.bar(horizontes, p_sube, width,
            bottom=[p_baja[i] + p_estable[i] for i in range(len(p_baja))],
            label='Sube', color=COLORES['sube'])
    
    ax1.set_xlabel('Horizonte (meses)', fontsize=10)
    ax1.set_ylabel('Probabilidad', fontsize=10)
    ax1.set_title('Probabilidades de Dirección (Monte Carlo)', fontsize=11, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.set_ylim(0, 1)
    ax1.set_xticks(horizontes)
    
    # Agregar etiquetas de porcentaje dominante
    for i, h in enumerate(horizontes):
        prob_max = max(p_sube[i], p_estable[i], p_baja[i])
        if prob_max == p_sube[i]:
            label, pos = f"{p_sube[i]:.0%}", p_baja[i] + p_estable[i] + p_sube[i]/2
        elif prob_max == p_estable[i]:
            label, pos = f"{p_estable[i]:.0%}", p_baja[i] + p_estable[i]/2
        else:
            label, pos = f"{p_baja[i]:.0%}", p_baja[i]/2
        ax1.text(h, pos, label, ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Gráfico Markov (si aplica)
    if ax2 is not None:
        p_sube_m = [p.prob_markov_sube for p in pronosticos]
        p_baja_m = [p.prob_markov_baja for p in pronosticos]
        p_estable_m = [1 - p_sube_m[i] - p_baja_m[i] for i in range(len(p_sube_m))]
        
        ax2.bar(horizontes, p_baja_m, width, label='Baja', color=COLORES['baja'])
        ax2.bar(horizontes, p_estable_m, width, bottom=p_baja_m,
                label='Estable', color=COLORES['estable'])
        ax2.bar(horizontes, p_sube_m, width,
                bottom=[p_baja_m[i] + p_estable_m[i] for i in range(len(p_baja_m))],
                label='Sube', color=COLORES['sube'])
        
        ax2.set_xlabel('Horizonte (meses)', fontsize=10)
        ax2.set_ylabel('Probabilidad', fontsize=10)
        ax2.set_title('Probabilidades de Dirección (Markov)', fontsize=11, fontweight='bold')
        ax2.legend(loc='upper right', fontsize=9)
        ax2.set_ylim(0, 1)
        ax2.set_xticks(horizontes)
    
    plt.tight_layout()
    
    if guardar_path:
        fig.savefig(guardar_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"✓ Gráfico de probabilidades guardado en: {guardar_path}")
    
    return fig


def plot_confianza_horizonte(resultado: 'ResultadoForecast',
                              figsize: tuple = (10, 4),
                              guardar_path: Optional[str] = None) -> plt.Figure:
    """
    Visualiza cómo decae la confianza con el horizonte.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    horizontes = [p.horizonte for p in resultado.pronosticos]
    confianzas = [p.indice_confianza for p in resultado.pronosticos]
    
    # Crear gradiente de colores según confianza
    colores = []
    for c in confianzas:
        if c >= 70:
            colores.append('#27AE60')  # Verde
        elif c >= 50:
            colores.append('#F39C12')  # Amarillo
        else:
            colores.append('#E74C3C')  # Rojo
    
    bars = ax.bar(horizontes, confianzas, color=colores, edgecolor='white', linewidth=1)
    
    # Línea de tendencia
    ax.plot(horizontes, confianzas, color='#2C3E50', linewidth=2, marker='o', markersize=5)
    
    # Líneas de referencia
    ax.axhline(y=70, color='#27AE60', linestyle='--', alpha=0.5, label='Alta (≥70%)')
    ax.axhline(y=50, color='#F39C12', linestyle='--', alpha=0.5, label='Media (≥50%)')
    
    # Etiquetas
    for bar, conf in zip(bars, confianzas):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{conf:.0f}%', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Horizonte (meses)', fontsize=10)
    ax.set_ylabel('Índice de Confianza (%)', fontsize=10)
    ax.set_title('Decay de Confianza por Horizonte', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.set_xticks(horizontes)
    ax.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    
    if guardar_path:
        fig.savefig(guardar_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
    
    return fig


def plot_trayectorias_mc(resultado: 'ResultadoForecast',
                          serie_historica: pd.Series,
                          n_mostrar: int = 100,
                          figsize: tuple = (12, 6),
                          guardar_path: Optional[str] = None) -> plt.Figure:
    """
    Visualiza trayectorias individuales de Monte Carlo.
    Útil para entender la dispersión de posibles futuros.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Serie histórica
    ax.plot(serie_historica.index, serie_historica.values,
            color=COLORES['historico'], linewidth=2.5, label='Histórico', zorder=10)
    
    # Fechas de pronóstico
    fechas_forecast = [p.fecha for p in resultado.pronosticos]
    fecha_conexion = serie_historica.index[-1]
    valor_conexion = serie_historica.iloc[-1]
    
    fechas_plot = [fecha_conexion] + fechas_forecast
    
    # Seleccionar trayectorias aleatorias
    n_total = resultado.trayectorias_mc.shape[0]
    indices = np.random.choice(n_total, min(n_mostrar, n_total), replace=False)
    
    # Plotear trayectorias
    for i in indices:
        trayectoria = [valor_conexion] + list(resultado.trayectorias_mc[i, :])
        ax.plot(fechas_plot, trayectoria, color=COLORES['pronostico'],
                alpha=0.1, linewidth=0.5)
    
    # Pronóstico mediano
    valores_median = [p.punto_estimado for p in resultado.pronosticos]
    valores_plot = [valor_conexion] + valores_median
    ax.plot(fechas_plot, valores_plot, color=COLORES['pronostico'],
            linewidth=2, linestyle='--', label='Mediana', zorder=11)
    
    ax.axvline(x=fecha_conexion, color='gray', linestyle='--', alpha=0.5)
    
    ax.set_xlabel('Fecha', fontsize=10)
    ax.set_ylabel('Valor (%)', fontsize=10)
    ax.set_title(f'Trayectorias Monte Carlo ({n_mostrar} de {n_total} simulaciones)',
                 fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if guardar_path:
        fig.savefig(guardar_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
    
    return fig


def generar_dashboard_completo(serie_historica: pd.Series,
                                resultado: 'ResultadoForecast',
                                umbral: Optional[float] = None,
                                guardar_path: Optional[str] = None) -> plt.Figure:
    """
    Genera dashboard completo con todos los componentes.
    """
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.25)
    
    # 1. Fanplot principal (ocupa dos columnas)
    ax1 = fig.add_subplot(gs[0, :])
    
    # Datos para fanplot
    fechas_forecast = [p.fecha for p in resultado.pronosticos]
    valores_forecast = [p.punto_estimado for p in resultado.pronosticos]
    fecha_conexion = serie_historica.index[-1]
    valor_conexion = serie_historica.iloc[-1]
    
    fechas_plot = [fecha_conexion] + fechas_forecast
    valores_plot = [valor_conexion] + valores_forecast
    
    int_80_l = [valor_conexion] + [p.intervalo_80[0] for p in resultado.pronosticos]
    int_80_u = [valor_conexion] + [p.intervalo_80[1] for p in resultado.pronosticos]
    
    ax1.plot(serie_historica.index, serie_historica.values,
             color=COLORES['historico'], linewidth=2, label='Histórico')
    ax1.fill_between(fechas_plot, int_80_l, int_80_u,
                     color=COLORES['intervalo_80'], alpha=0.6, label='Int. 80%')
    ax1.plot(fechas_plot, valores_plot, color=COLORES['pronostico'],
             linewidth=2, linestyle='--', marker='o', markersize=4, label='Pronóstico')
    
    if umbral:
        ax1.axhline(y=umbral, color=COLORES['umbral'], linestyle=':', linewidth=2)
    
    ax1.axvline(x=fecha_conexion, color='gray', linestyle='--', alpha=0.5)
    ax1.set_title(f'Pronóstico Probabilístico: {resultado.indicador}',
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylabel('Valor (%)')
    
    # 2. Probabilidades de dirección
    ax2 = fig.add_subplot(gs[1, 0])
    horizontes = [p.horizonte for p in resultado.pronosticos]
    p_sube = [p.prob_sube for p in resultado.pronosticos]
    p_baja = [p.prob_baja for p in resultado.pronosticos]
    p_estable = [p.prob_estable for p in resultado.pronosticos]
    
    width = 0.6
    ax2.bar(horizontes, p_baja, width, label='Baja', color=COLORES['baja'])
    ax2.bar(horizontes, p_estable, width, bottom=p_baja,
            label='Estable', color=COLORES['estable'])
    ax2.bar(horizontes, p_sube, width,
            bottom=[p_baja[i] + p_estable[i] for i in range(len(horizontes))],
            label='Sube', color=COLORES['sube'])
    
    ax2.set_title('Probabilidades de Dirección', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Horizonte (meses)')
    ax2.set_ylabel('Probabilidad')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_ylim(0, 1)
    
    # 3. Confianza
    ax3 = fig.add_subplot(gs[1, 1])
    confianzas = [p.indice_confianza for p in resultado.pronosticos]
    colores_conf = ['#27AE60' if c >= 70 else '#F39C12' if c >= 50 else '#E74C3C' for c in confianzas]
    
    ax3.bar(horizontes, confianzas, color=colores_conf, edgecolor='white')
    ax3.plot(horizontes, confianzas, color='#2C3E50', linewidth=2, marker='o', markersize=4)
    ax3.axhline(y=70, color='#27AE60', linestyle='--', alpha=0.5)
    ax3.axhline(y=50, color='#F39C12', linestyle='--', alpha=0.5)
    
    ax3.set_title('Índice de Confianza', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Horizonte (meses)')
    ax3.set_ylabel('Confianza (%)')
    ax3.set_ylim(0, 105)
    
    # 4. Tabla resumen
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')
    
    # Crear tabla
    tabla_data = []
    for p in resultado.pronosticos[:6]:  # Mostrar primeros 6 meses
        tabla_data.append([
            p.fecha.strftime('%Y-%m'),
            f"t+{p.horizonte}",
            f"{p.punto_estimado:.2f}%",
            f"[{p.intervalo_80[0]:.1f}, {p.intervalo_80[1]:.1f}]",
            f"{p.prob_sube:.0%}",
            f"{p.prob_baja:.0%}",
            f"{p.indice_confianza:.0f}%"
        ])
    
    columnas = ['Fecha', 'Horizonte', 'Pronóstico', 'Int. 80%', 'P(↑)', 'P(↓)', 'Confianza']
    
    tabla = ax4.table(cellText=tabla_data, colLabels=columnas,
                      loc='center', cellLoc='center',
                      colColours=['#3498DB']*len(columnas))
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1.2, 1.5)
    
    # Colorear encabezados
    for key, cell in tabla.get_celld().items():
        if key[0] == 0:  # Header row
            cell.set_text_props(color='white', fontweight='bold')
    
    plt.suptitle(f'Dashboard de Pronóstico: {resultado.indicador}\n'
                 f'({resultado.n_simulaciones} simulaciones | Generado: {pd.Timestamp.now().strftime("%Y-%m-%d")})',
                 fontsize=14, fontweight='bold', y=0.98)
    
    if guardar_path:
        fig.savefig(guardar_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"✓ Dashboard guardado en: {guardar_path}")
    
    return fig


def generar_reporte_texto(resultado: 'ResultadoForecast',
                           umbral_nombre: str = "regulatorio") -> str:
    """
    Genera un reporte en texto con los hallazgos principales.
    """
    p1 = resultado.pronosticos[0]
    p6 = resultado.pronosticos[5] if len(resultado.pronosticos) > 5 else resultado.pronosticos[-1]
    p12 = resultado.pronosticos[-1]
    
    reporte = f"""
================================================================================
REPORTE DE PRONÓSTICO PROBABILÍSTICO
================================================================================
Indicador: {resultado.indicador}
Fecha de generación: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
Simulaciones: {resultado.n_simulaciones:,}
Horizonte: {resultado.horizonte_total} meses

PRONÓSTICOS CLAVE
-----------------
• Próximo mes (t+1):
  - Valor esperado: {p1.punto_estimado:.2f}%
  - Intervalo 80%: [{p1.intervalo_80[0]:.2f}%, {p1.intervalo_80[1]:.2f}%]
  - Probabilidad de subir: {p1.prob_sube:.0%}
  - Confianza: {p1.indice_confianza:.0f}%

• A 6 meses (t+6):
  - Valor esperado: {p6.punto_estimado:.2f}%
  - Intervalo 80%: [{p6.intervalo_80[0]:.2f}%, {p6.intervalo_80[1]:.2f}%]
  - Probabilidad de subir: {p6.prob_sube:.0%}
  - Confianza: {p6.indice_confianza:.0f}%

• A 12 meses (t+{p12.horizonte}):
  - Valor esperado: {p12.punto_estimado:.2f}%
  - Intervalo 80%: [{p12.intervalo_80[0]:.2f}%, {p12.intervalo_80[1]:.2f}%]
  - Probabilidad de subir: {p12.prob_sube:.0%}
  - Confianza: {p12.indice_confianza:.0f}%
"""
    
    if p1.prob_cruce_umbral is not None:
        reporte += f"""
RIESGO DE CRUCE DE UMBRAL {umbral_nombre.upper()}
--------------------------------------------------
• Umbral: {p1.umbral_evaluado:.2f}%
• P(cruce) a 1 mes: {p1.prob_cruce_umbral:.1%}
• P(cruce) a 6 meses: {p6.prob_cruce_umbral:.1%}
• P(cruce) a 12 meses: {p12.prob_cruce_umbral:.1%}
"""
    
    reporte += f"""
MÉTRICAS DE TENDENCIA
---------------------
• Probabilidad de tendencia alcista: {resultado.metricas_resumen.get('prob_tendencia_alcista', 0):.0%}
• Probabilidad de tendencia bajista: {resultado.metricas_resumen.get('prob_tendencia_bajista', 0):.0%}
• Confianza promedio del pronóstico: {resultado.metricas_resumen.get('confianza_promedio', 0):.0f}%
================================================================================
"""
    
    return reporte


# =============================================================================
# EJEMPLO DE USO
# =============================================================================

if __name__ == "__main__":
    from etapa1_exploracion import crear_dataset_ejemplo
    from etapa3_forecast_probabilistico import ForecastProbabilistico
    from scipy.signal import detrend
    
    print("="*70)
    print("ETAPA 4: VISUALIZACIÓN Y OUTPUT - DEMO")
    print("="*70)
    
    # Cargar datos
    df = crear_dataset_ejemplo()
    indicador = 'liquidez_inmediata'
    serie = df[indicador]
    
    # Generar pronóstico (simplificado)
    horizonte = 12
    tendencia = np.polyfit(range(len(serie)), serie.values, 1)
    pronostico_base = np.polyval(tendencia, range(len(serie), len(serie) + horizonte))
    residuos = detrend(serie.values)
    
    forecaster = ForecastProbabilistico(n_simulaciones=1000)
    resultado = forecaster.generar_forecast(
        serie=serie,
        pronostico_base=pronostico_base,
        residuos=residuos,
        horizonte=horizonte,
        umbral_regulatorio=15.0,
        tipo_umbral='menor',
        diagnostico={'tipo_serie': 'mixta', 'nivel_caos': 'medio'}
    )
    
    # Generar visualizaciones
    print("\nGenerando visualizaciones...")
    
    # Fanplot
    plot_fanplot(serie, resultado, umbral=15.0,
                 guardar_path='fanplot_liquidez.png')
    
    # Probabilidades
    plot_probabilidades_direccion(resultado,
                                   guardar_path='probabilidades_direccion.png')
    
    # Dashboard completo
    generar_dashboard_completo(serie, resultado, umbral=15.0,
                               guardar_path='dashboard_completo.png')
    
    # Reporte texto
    reporte = generar_reporte_texto(resultado, "de liquidez mínima")
    print(reporte)
    
    print("\n✓ Visualizaciones generadas exitosamente")