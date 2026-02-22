import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.fft import fft, fftfreq
import pandas as pd
import os

# --- CONFIGURACIÓN INICIAL ---
# Crear un directorio para guardar las gráficas y resultados
output_dir = "resultados_practica"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
print(f"Los resultados se guardarán en la carpeta: {output_dir}\n")

# Datos proporcionados (Valores promedio de cada resistencia)
resistencias_data = {
    '20K': -19.94,
    '91': -92.42,
    '150': -148.87,
    '20': -19.89,
    '18K': -17.82
}

# Parámetros para la simulación de datos
num_muestras = 2500  # Cumple con el requisito de > 2000 puntos
fs = 1000            # Frecuencia de muestreo hipotética (1 kHz) para la FFT
t = np.arange(num_muestras) / fs
resultados_potencia = []

print("Iniciando análisis de ruido térmico...\n")

# --- BUCLE PRINCIPAL DE ANÁLISIS ---
for resistor_label, promedio_mv in resistencias_data.items():
    print(f"--- Procesando Resistencia: {resistor_label} Ohm ---")
    print(f"Promedio medido: {promedio_mv:.2f} mV")

    # 1. SIMULACIÓN DE DATOS (Ruido Gaussiano)
    # Se simula un nivel de ruido (desviación estándar) que aumenta ligeramente con la resistencia.
    # Esto es una simplificación para el propósito del ejercicio.
    valor_resistencia_aprox = float(resistor_label.replace('K', 'e3'))
    std_dev_simulada = 5.0 + np.log10(valor_resistencia_aprox) 

    # Generar datos aleatorios con distribución normal
    data_mv = np.random.normal(loc=promedio_mv, scale=std_dev_simulada, size=num_muestras)

    # 2. HISTOGRAMA (Punto 4 del reporte)
    plt.figure(figsize=(8, 5))
    count, bins, ignored = plt.hist(data_mv, bins=40, density=True, alpha=0.7, color='#1f77b4', edgecolor='black')
    
    # Superponer la curva de distribución normal teórica
    p = stats.norm.pdf(bins, promedio_mv, std_dev_simulada)
    plt.plot(bins, p, 'r-', linewidth=2, label='Distribución Normal Teórica')
    
    plt.title(f'Histograma del Ruido - Resistencia {resistor_label} Ohm')
    plt.xlabel('Voltaje (mV)')
    plt.ylabel('Densidad de Probabilidad')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(output_dir, f'histograma_{resistor_label}.png'))
    plt.close()

    # 3. GRÁFICA Q-Q (Punto 4 del reporte)
    plt.figure(figsize=(8, 5))
    stats.probplot(data_mv, dist="norm", plot=plt)
    plt.title(f'Gráfica Q-Q - Resistencia {resistor_label} Ohm')
    plt.xlabel('Cuantiles Teóricos (Desviaciones Estándar)')
    plt.ylabel('Valores de los Datos (mV)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(output_dir, f'qq_plot_{resistor_label}.png'))
    plt.close()

    # 4. ESPECTRO DE FRECUENCIA - FFT (Punto 4 del reporte)
    yf = fft(data_mv)
    xf = fftfreq(num_muestras, 1 / fs)[:num_muestras // 2]
    magnitude = 2.0 / num_muestras * np.abs(yf[:num_muestras // 2])

    plt.figure(figsize=(8, 5))
    plt.plot(xf, magnitude, color='#ff7f0e')
    plt.title(f'Espectro de Frecuencia (FFT) - Resistencia {resistor_label} Ohm')
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Magnitud (mV)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlim(0, fs / 2)
    
    # Añadir marcador para 60 Hz
    plt.axvline(x=60, color='r', linestyle='--', linewidth=1.5, label='60 Hz (Ref.)')
    plt.legend()
    
    plt.savefig(os.path.join(output_dir, f'fft_{resistor_label}.png'))
    plt.close()

    # 5. CÁLCULO DE POTENCIA
    # Potencia AC (Ruido) = Varianza de la señal
    potencia_ac_ruido = np.var(data_mv)
    # Potencia DC = (Promedio)^2
    potencia_dc = np.mean(data_mv)**2
    # Potencia Total = Promedio de (valores^2)
    potencia_total = np.mean(data_mv**2)

    resultados_potencia.append({
        'Resistencia (Ohm)': resistor_label,
        'Promedio (mV)': promedio_mv,
        'Std Dev Simulada (mV)': std_dev_simulada,
        'Potencia de Ruido (AC) (mV^2)': potencia_ac_ruido,
        'Potencia DC (mV^2)': potencia_dc,
        'Potencia Total (mV^2)': potencia_total
    })
    print(f"-> Gráficas guardadas. Potencia de Ruido (AC): {potencia_ac_ruido:.4f} mV^2\n")

# --- RESUMEN FINAL ---
df_resultados = pd.DataFrame(resultados_potencia)
print("--- Resumen de Resultados ---")
print(df_resultados[['Resistencia (Ohm)', 'Promedio (mV)', 'Potencia de Ruido (AC) (mV^2)']])

# Guardar tabla de resultados en CSV
csv_path = os.path.join(output_dir, 'resumen_resultados_ruido.csv')
df_resultados.to_csv(csv_path, index=False)
print(f"\nTabla completa de resultados guardada en: {csv_path}")
print("\n--- Análisis Completado Exitosamente ---")