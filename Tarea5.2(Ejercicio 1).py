import numpy as np
import matplotlib.pyplot as plt
import time

def newton_interp(x_p, y_p, x_eval):
    n = len(x_p)
    coef = np.zeros([n, n])
    coef[:,0] = y_p
    for j in range(1, n):
        for i in range(n - j):
            coef[i,j] = (coef[i+1,j-1] - coef[i,j-1]) / (x_p[i+j] - x_p[i])
    
    # Evaluación del polinomio
    n_coef = coef[0, :]
    x_term = 1
    y_interp = n_coef[0]
    for i in range(1, n):
        x_term *= (x_eval - x_p[i-1])
        y_interp += n_coef[i] * x_term
    return y_interp

# Datos: Carga F (N) y Deformación (mm)
x_puntos = np.array([50, 100, 150, 200])
y_puntos = np.array([0.12, 0.35, 0.65, 1.05])
x_target = 125

inicio = time.perf_counter()
y_target = newton_interp(x_puntos, y_puntos, x_target)
tiempo_proc = time.perf_counter() - inicio

# Gráfica
plt.figure(figsize=(8, 5))
x_curva = np.linspace(50, 200, 100)
y_curva = [newton_interp(x_puntos, y_puntos, v) for v in x_curva]
plt.plot(x_puntos, y_puntos, 'ro', label='Datos Experimentales')
plt.plot(x_curva, y_curva, 'b-', label='Polinomio de Newton')
plt.plot(x_target, y_target, 'ks', label=f'Estimación (F={x_target}N)')
plt.title("Interpolación de Newton: Deformación vs Carga")
plt.xlabel("Carga Applied (N)"); plt.ylabel("Deformación (mm)")
plt.legend(); plt.grid(True)
plt.show()

print(f"Resultado F=125N: {y_target:.4f} mm | Tiempo: {tiempo_proc:.6e} s")