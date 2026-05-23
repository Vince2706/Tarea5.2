import numpy as np
import matplotlib.pyplot as plt
import time

# 1. Implementación del Método de Newton (Diferencias Divididas)
def newton_interp(x_p, y_p, x_eval):
    n = len(x_p)
    coef = np.zeros([n, n])
    coef[:,0] = y_p
    
    # Construcción de la tabla de diferencias divididas
    for j in range(1, n):
        for i in range(n - j):
            coef[i,j] = (coef[i+1,j-1] - coef[i,j-1]) / (x_p[i+j] - x_p[i])
    
    # Evaluación del polinomio en x_eval
    n_coef = coef[0, :]
    x_term = 1
    y_interp = n_coef[0]
    for i in range(1, n):
        x_term *= (x_eval - x_p[i-1])
        y_interp += n_coef[i] * x_term
    return y_interp

# 2. Datos del problema: Velocidad (m/s) y Coeficiente Cd
x_puntos = np.array([10, 20, 30, 40, 50, 60])
y_puntos = np.array([0.32, 0.30, 0.28, 0.27, 0.26, 0.25])
x_target = 35

# 3. Cálculo de la estimación y tiempo de procesamiento
inicio = time.perf_counter()
y_target = newton_interp(x_puntos, y_puntos, x_target)
tiempo_proc = time.perf_counter() - inicio

# --- GENERACIÓN DE SALIDAS ---

# Ventana 1: Gráfica del ajuste aerodinámico
plt.figure("Ejercicio 3 - Arrastre Aerodinámico", figsize=(8, 5))
x_curva = np.linspace(10, 60, 100)
y_curva = [newton_interp(x_puntos, y_puntos, v) for v in x_curva]

plt.plot(x_puntos, y_puntos, 'ko', label='Datos Túnel de Viento')
plt.plot(x_curva, y_curva, 'm-', label='Polinomio de Newton')
plt.axvline(x_target, color='gray', linestyle=':', label=f'Objetivo {x_target} m/s')
plt.scatter(x_target, y_target, color='red', s=100, zorder=5, label='Estimación')

plt.title("Coeficiente de Arrastre (Cd) vs Velocidad")
plt.xlabel("Velocidad (m/s)"); plt.ylabel("Cd")
plt.legend(); plt.grid(True)
plt.show(block=False)

# Ventana 2: Tabla de resultados para el informe
fig, ax = plt.subplots(num="Ejercicio 3 - Tabla de Resultados", figsize=(8, 3))
ax.axis('off')
columnas = ['Velocidad (m/s)', 'Cd Estimado', 'Tiempo CPU']
datos_tabla = [[x_target, f"{y_target:.4f}", f"{tiempo_proc:.6e} s"]]
ax.table(cellText=datos_tabla, colLabels=columnas, loc='center', cellLoc='center')
plt.show()

print(f"Resultado V=35 m/s: {y_target:.4f} | Tiempo: {tiempo_proc:.6e} s")