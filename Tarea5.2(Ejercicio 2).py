import numpy as np
import matplotlib.pyplot as plt
import time

# 1. Implementación del Método de Newton (Diferencias Divididas)
def newton_interp(x_p, y_p, x_eval):
    n = len(x_p)
    # Crear la tabla de diferencias divididas
    coef = np.zeros([n, n])
    coef[:,0] = y_p
    
    for j in range(1, n):
        for i in range(n - j):
            coef[i,j] = (coef[i+1,j-1] - coef[i,j-1]) / (x_p[i+j] - x_p[i])
    
    # Evaluación del polinomio de Newton
    n_coef = coef[0, :]
    x_term = 1
    y_interp = n_coef[0]
    for i in range(1, n):
        x_term *= (x_eval - x_p[i-1])
        y_interp += n_coef[i] * x_term
    return y_interp

# 2. Datos del problema: Temperatura (C) y Eficiencia (%)
x_puntos = np.array([200, 250, 300, 350, 400])
y_puntos = np.array([30, 35, 40, 46, 53])
x_target = 275

# 3. Cálculo de la predicción y medición del tiempo
inicio = time.perf_counter()
y_target = newton_interp(x_puntos, y_puntos, x_target)
tiempo_proc = time.perf_counter() - inicio

# --- GENERACIÓN DE RESULTADOS ---

# Ventana 1: Gráfica de la Eficiencia
plt.figure("Ejercicio 2 - Eficiencia Térmica", figsize=(8, 5))
x_curva = np.linspace(200, 400, 100)
y_curva = [newton_interp(x_puntos, y_puntos, v) for v in x_curva]

plt.plot(x_puntos, y_puntos, 'go', label='Datos experimentales')
plt.plot(x_curva, y_curva, 'r--', label='Polinomio de Newton')
plt.scatter(x_target, y_target, color='blue', s=100, marker='D', zorder=5, label=f'Predicción en {x_target}°C')

plt.title("Eficiencia del Motor vs Temperatura")
plt.xlabel("Temperatura (°C)"); plt.ylabel("Eficiencia (%)")
plt.legend(); plt.grid(True)
plt.show(block=False)

# Ventana 2: Tabla de Resultados para Word
fig, ax = plt.subplots(num="Ejercicio 2 - Tabla", figsize=(8, 3))
ax.axis('off')
columnas = ['Temperatura (°C)', 'Eficiencia (%)', 'Tiempo de Procesamiento']
datos_tabla = [[x_target, f"{y_target:.4f}", f"{tiempo_proc:.6e} s"]]
ax.table(cellText=datos_tabla, colLabels=columnas, loc='center', cellLoc='center')
plt.show()

print(f"Resultado T=275°C: {y_target:.4f}% | Tiempo: {tiempo_proc:.6e} s")