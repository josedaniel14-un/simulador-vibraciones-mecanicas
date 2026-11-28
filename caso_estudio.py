"""
caso_estudio.py
================

Caso de estudio obligatorio (sección 2.4 del enunciado): suspensión de
un vehículo real, modelada como un sistema de "cuarto de vehículo"
(2 GDL) usando las clases de modelo.py y solucionador.py, SIN abrir la
interfaz gráfica. Este script genera:

- Los parámetros característicos (wn, fn, zeta) del modo de la masa
  suspendida y una discusión de confort.
- La respuesta al pasar por un reductor de velocidad (resalto/"policía
  acostado"), modelado como un perfil de carretera de medio seno.
- Un barrido de velocidad sobre una carretera ondulada para encontrar
  la velocidad crítica de resonancia.
- Una propuesta de mejora (cambio de c2) y su comparación.

Convención de las dos masas
----------------------------
La clase SistemaVibratorio2GDL implementa las ecuaciones del
enunciado (sección 1.7) tal como están escritas: la masa "m1" (índice
0, variable x1) es la que está unida DIRECTAMENTE al soporte fijo por
k1 y c1, y la masa "m2" (índice 1, variable x2) cuelga de m1 a través
de k2 y c2. En el modelo de "cuarto de vehículo", la pieza que toca el
piso por el neumático es la RUEDA, así que aquí:

    m1, k1, c1  ->  masa NO suspendida (rueda) + neumático
    m2, k2, c2  ->  masa SUSPENDIDA (carrocería) + resorte/amortiguador
                    de la suspensión

y la excitación del camino y(t) entra como fuerza equivalente sobre la
ecuación de m1 (F1 = k1*y + c1*y'), exactamente igual que en el caso de
1 GDL de la sección 1.4 ("excitación por la base").

Fuente de los datos del vehículo
---------------------------------
Los valores de masa suspendida, masa no suspendida, rigidez y
amortiguamiento de la suspensión, y rigidez del neumático corresponden
a un conjunto de parámetros de "cuarto de vehículo" ampliamente citado
en la literatura de control de suspensiones activas (vehículo tipo
sedán), tomado de:

    Tabla 1 en: "Modeling and Simulation of an Active Car Suspension
    with a Robust LQR Controller under Road Disturbance, Parameter
    Uncertainty and White Noise" (arXiv:2508.02906, 2025).
    https://arxiv.org/abs/2508.02906

    Masa suspendida (carrocería, por rueda) = 234   kg
    Masa no suspendida (rueda)              = 43    kg
    Rigidez de la suspensión                = 26000 N/m
    Amortiguador de la suspensión            = 1544  N*s/m
    Rigidez del neumático                    = 100000 N/m
    Amortiguamiento del neumático (despreciable) = 0 N*s/m

Cada grupo debe reemplazar o contrastar estos valores con los de un
vehículo propio (ficha técnica, foro técnico o medición), como pide el
enunciado; aquí se dejan como referencia de un caso realista y
documentado para que el script sea ejecutable de inmediato.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # script de consola: no necesita Tkinter
import matplotlib.pyplot as plt

from modelo import SistemaVibratorio2GDL
from solucionador import Solucionador


# ---------------------------------------------------------------------
# 1) Parámetros del vehículo (por rueda) y parámetros característicos
# ---------------------------------------------------------------------
m_carroceria = 234.0   # masa suspendida, por rueda (kg)
m_rueda = 43.0          # masa no suspendida (kg)
k_neumatico = 100_000.0  # rigidez del neumático (N/m)
k_suspension = 26_000.0  # rigidez del resorte de suspensión (N/m)
c_neumatico = 0.0        # amortiguamiento del neumático, despreciable (N*s/m)
c_suspension = 1544.0    # amortiguador de la suspensión (N*s/m)

# m1/k1/c1 = rueda (toca el piso); m2/k2/c2 = carrocería (cuelga de la rueda)
sistema = SistemaVibratorio2GDL(
    m1=m_rueda, m2=m_carroceria,
    k1=k_neumatico, k2=k_suspension,
    c1=c_neumatico, c2=c_suspension,
)
sol = Solucionador(sistema)

w1, w2, modo1, modo2 = sistema.frecuencias_naturales_y_modos()
f1, f2 = w1 / (2 * np.pi), w2 / (2 * np.pi)

# Para comparar con el criterio de confort (sección 2.4), se aproxima
# la razón de amortiguamiento del modo de la carrocería tratándola
# como un sistema de 1 GDL equivalente m_carroceria - k_suspension -
# c_suspension (aproximación estándar cuando m_rueda << m_carroceria y
# k_neumatico >> k_suspension, válida aquí).
wn_aprox = np.sqrt(k_suspension / m_carroceria)
zeta_aprox = c_suspension / (2 * np.sqrt(k_suspension * m_carroceria))

print("=" * 70)
print("1) PARÁMETROS CARACTERÍSTICOS DE LA SUSPENSIÓN (modelo 2 GDL)")
print("=" * 70)
print(f"Frecuencia natural modo 1 (rueda, dominante):       w1 = {w1:.3f} rad/s  "
      f"-> f1 = {f1:.3f} Hz")
print(f"Frecuencia natural modo 2 (carrocería, dominante):  w2 = {w2:.3f} rad/s  "
      f"-> f2 = {f2:.3f} Hz")
print(f"Aproximación 1 GDL de la carrocería (m2-k2-c2):     "
      f"wn = {wn_aprox:.3f} rad/s -> fn = {wn_aprox/2/np.pi:.3f} Hz, "
      f"zeta = {zeta_aprox:.3f}")
print(
    "Discusión: los valores típicos de confort para automóviles de "
    "pasajeros son fn entre 1 y 1.5 Hz y zeta entre 0.2 y 0.4 (Rao, "
    "2012, cap. 9). La frecuencia obtenida aquí (~{:.2f} Hz) y el "
    "amortiguamiento (~{:.2f}) ".format(wn_aprox / 2 / np.pi, zeta_aprox)
    + ("SÍ están" if 1.0 <= wn_aprox / 2 / np.pi <= 1.5 and 0.2 <= zeta_aprox <= 0.4
       else "NO están completamente")
    + " dentro del rango típico de confort. El otro modo del sistema "
    "(~{:.1f} Hz) corresponde principalmente al salto de la rueda "
    "sobre el neumático ('wheel hop') y es el que domina la "
    "transmisión de las irregularidades pequeñas del pavimento.".format(
        f1 if f1 > f2 else f2
    )
)

# ---------------------------------------------------------------------
# 2) Paso por un reductor de velocidad ("policía acostado")
# ---------------------------------------------------------------------
def perfil_reductor(t, V, h=0.08, L=0.5):
    """Perfil de carretera y(t) para un reductor de velocidad de altura
    h (m) y longitud L (m), cruzado a velocidad V (m/s): un pulso de
    medio seno de duración t_d = L/V."""
    t = np.asarray(t, dtype=float)
    t_d = L / V
    y = np.where((t >= 0) & (t <= t_d), h * np.sin(np.pi * t / t_d), 0.0)
    return y


def derivada_y(t, V, h=0.08, L=0.5):
    t_d = L / V
    dy = np.where(
        (np.asarray(t) >= 0) & (np.asarray(t) <= t_d),
        h * (np.pi / t_d) * np.cos(np.pi * t / t_d),
        0.0,
    )
    return dy


def simular_perfil(sis, y_func, ydot_func, t_sim, n=3000):
    """Simula el sistema de 2 GDL con un perfil de carretera y(t)
    aplicado a través de k1, c1 (rueda apoyada sobre el camino, que es
    la masa 1 en la convención de esta clase)."""
    sol_local = Solucionador(sis)
    t = np.linspace(0, t_sim, n)
    F1_func = lambda tt: sis.k1 * y_func(tt) + sis.c1 * ydot_func(tt)
    x_rueda, x_carroceria, v_rueda, v_carroceria = sol_local.numerica_2gdl(
        t, x0=[0, 0], v0=[0, 0], F1_func=F1_func
    )
    return t, x_rueda, x_carroceria


V_bache_kmh = 20.0
V_bache = V_bache_kmh / 3.6
t_b, x_rueda_b, x_carr_b = simular_perfil(
    sistema,
    lambda t: perfil_reductor(t, V_bache),
    lambda t: derivada_y(t, V_bache),
    t_sim=2.0,
)
print("\n" + "=" * 70)
print("2) PASO POR UN REDUCTOR DE VELOCIDAD")
print("=" * 70)
print(f"Velocidad de paso: {V_bache_kmh:.0f} km/h")
print(f"Aceleración vertical máxima de la carrocería (aprox., por diferencias "
      f"finitas de x_carroceria): "
      f"{np.max(np.abs(np.gradient(np.gradient(x_carr_b, t_b), t_b))):.3f} m/s^2")
print(f"Desplazamiento máximo de la carrocería: {np.max(np.abs(x_carr_b))*100:.2f} cm")

# ---------------------------------------------------------------------
# 3) Barrido de velocidad en carretera ondulada: velocidad crítica
# ---------------------------------------------------------------------
# La amplitud estacionaria |X_carroceria / Y| se calcula de forma exacta
# resolviendo el sistema lineal en el dominio de la frecuencia
# (y = Y*exp(i w t)), el mismo principio que la curva M(r) del Módulo 2
# pero generalizado a 2 GDL con álgebra compleja. Esto evita el error
# numérico de medir la amplitud de una simulación en el tiempo antes de
# que el transitorio haya decaído por completo.
def amplitud_estacionaria_carroceria(sis, w, Y):
    """|X_carroceria| en estado estacionario para una base que se mueve
    como y(t) = Y*sin(w t), resolviendo (K - w^2 M + i w C) X = F, con
    F aplicada sobre la rueda (DOF 1, unida directamente al camino)."""
    Mm, Cm, Km = sis.M, sis.C, sis.K
    A = Km - (w ** 2) * Mm + 1j * w * Cm
    F = np.array([1j * w * sis.c1 + sis.k1, 0.0]) * Y
    X = np.linalg.solve(A, F)
    return abs(X[1])


lam = 6.0  # longitud de onda típica de una carretera ondulada, en metros
Y_onda = 0.01  # amplitud del perfil ondulado, 1 cm

velocidades_kmh = np.linspace(5, 150, 120)
amplitudes_carr = np.array([
    amplitud_estacionaria_carroceria(sistema, 2 * np.pi * (V_kmh / 3.6) / lam, Y_onda)
    for V_kmh in velocidades_kmh
])
idx_max = np.argmax(amplitudes_carr)
V_critica = velocidades_kmh[idx_max]

# Verificación puntual con una simulación en el tiempo en la velocidad
# crítica encontrada, dejando decaer bien el transitorio (muchos
# periodos y se descarta el primer 70% para medir solo el régimen
# estacionario).
w_critica = 2 * np.pi * (V_critica / 3.6) / lam
t_chk = np.linspace(0, 60 * (2 * np.pi / w_critica), 6000)
F1_chk = lambda tt: sistema.k1 * Y_onda * np.sin(w_critica * tt) + sistema.c1 * Y_onda * w_critica * np.cos(w_critica * tt)
x_rueda_chk, x_carr_chk, _, _ = sol.numerica_2gdl(t_chk, x0=[0, 0], v0=[0, 0], F1_func=F1_chk)
amplitud_chk = np.max(np.abs(x_carr_chk[int(0.7 * len(t_chk)):]))

print("\n" + "=" * 70)
print("3) BARRIDO DE VELOCIDAD SOBRE CARRETERA ONDULADA (λ = {:.1f} m)".format(lam))
print("=" * 70)
print(f"Velocidad crítica de resonancia (amplitud máxima de la carrocería): "
      f"{V_critica:.1f} km/h")
print(f"Amplitud de la carrocería en resonancia (solución en frecuencia): "
      f"{amplitudes_carr[idx_max]*100:.2f} cm (amplitud del camino: {Y_onda*100:.1f} cm)")
print(f"Verificación con simulación en el tiempo en régimen estacionario: "
      f"{amplitud_chk*100:.2f} cm (debe ser muy parecida a la anterior)")

# ---------------------------------------------------------------------
# 4) Propuesta de mejora: aumentar el amortiguamiento de la suspensión
# ---------------------------------------------------------------------
c2_mejorado = 2600.0  # propuesta: amortiguador más firme
sistema_mejorado = SistemaVibratorio2GDL(
    m1=m_rueda, m2=m_carroceria,
    k1=k_neumatico, k2=k_suspension,
    c1=c_neumatico, c2=c2_mejorado,
)

amplitudes_mejorado = np.array([
    amplitud_estacionaria_carroceria(sistema_mejorado, 2 * np.pi * (V_kmh / 3.6) / lam, Y_onda)
    for V_kmh in velocidades_kmh
])

print("\n" + "=" * 70)
print("4) PROPUESTA DE MEJORA: amortiguador de {:.0f} a {:.0f} N·s/m".format(c_suspension, c2_mejorado))
print("=" * 70)
print(f"Amplitud máxima original (en V_critica):  {amplitudes_carr[idx_max]*100:.2f} cm")
print(f"Amplitud máxima con el amortiguador nuevo: {amplitudes_mejorado[idx_max]*100:.2f} cm")
reduccion = 100 * (1 - amplitudes_mejorado[idx_max] / amplitudes_carr[idx_max])
print(f"Reducción de la amplitud en resonancia: {reduccion:.1f} %")

# ---------------------------------------------------------------------
# Gráficas del caso de estudio (se guardan como PNG para el informe)
# ---------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))

axs[0].plot(t_b, x_rueda_b * 100, label="rueda")
axs[0].plot(t_b, x_carr_b * 100, label="carrocería")
axs[0].set_xlabel("t (s)"); axs[0].set_ylabel("x (cm)")
axs[0].set_title(f"Paso por reductor a {V_bache_kmh:.0f} km/h")
axs[0].legend(); axs[0].grid(alpha=0.3)

axs[1].plot(velocidades_kmh, amplitudes_carr * 100, "o-", label=f"c = {c_suspension:.0f} N·s/m (original)")
axs[1].plot(velocidades_kmh, amplitudes_mejorado * 100, "s-", label=f"c = {c2_mejorado:.0f} N·s/m (mejorado)")
axs[1].axvline(V_critica, color="red", linestyle="--", alpha=0.6, label="velocidad crítica")
axs[1].set_xlabel("Velocidad (km/h)"); axs[1].set_ylabel("Amplitud carrocería (cm)")
axs[1].set_title(f"Carretera ondulada, λ={lam:.0f} m")
axs[1].legend(); axs[1].grid(alpha=0.3)

etiquetas = ["rueda", "carrocería"]
ancho = 0.35
pos = np.arange(2)
axs[2].bar(pos - ancho / 2, modo1 / np.max(np.abs(modo1)), ancho, label=f"Modo 1 ({f1:.2f} Hz)")
axs[2].bar(pos + ancho / 2, modo2 / np.max(np.abs(modo2)), ancho, label=f"Modo 2 ({f2:.2f} Hz)")
axs[2].set_xticks(pos); axs[2].set_xticklabels(etiquetas)
axs[2].set_title("Modos de vibración normalizados")
axs[2].legend(); axs[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("caso_estudio_suspension.png", dpi=200, bbox_inches="tight")
print("\nGráficas guardadas en: caso_estudio_suspension.png")
