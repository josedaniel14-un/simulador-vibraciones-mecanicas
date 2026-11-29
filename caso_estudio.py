"""
caso_estudio.py
================

Caso de estudio obligatorio (sección 2.4 del enunciado): suspensión
delantera de un Honda Civic sedán 2017, modelada como un sistema de
"cuarto de vehículo" (2 GDL) usando las clases de modelo.py y
solucionador.py, SIN abrir la interfaz gráfica. Este script calcula:

- Las frecuencias naturales, los modos y la razón de amortiguamiento
  de cada modo, y los compara con el rango de confort.
- La respuesta al pasar por un reductor de velocidad ("policía
  acostado"), modelado como un perfil de carretera de medio seno.
- Un barrido de velocidad sobre una carretera ondulada para encontrar
  la velocidad crítica de resonancia.
- Una propuesta de mejora (cambio de c2) y su comparación.

Al final guarda las gráficas en caso_estudio_suspension.png.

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

Vehículo y fuente de los datos
-------------------------------
Vehículo: Honda Civic sedán 2017 (décima generación). Ficha del
fabricante (Honda Canada, 2017): masa en vacío de la versión LX de
1257 kg y distancia entre ejes de 2.70 m.

Los fabricantes no publican la rigidez de los resortes ni el
coeficiente de los amortiguadores, así que se usan los parámetros del
modelo de medio vehículo del Civic 2017 publicados en:

    Fisha, S. E., Aga, A. G., y Wachamo, T. M. (2026). Modeling and
    controlling a half-car model suspension system using an ANFIS
    controller. PLOS ONE. https://doi.org/10.1371/journal.pone.0361999
    (Tabla 1; los autores los toman de Tiwari y Bhavikatti, 2020).

En ese modelo la masa suspendida es de 635 kg para medio vehículo; en
el cuarto de vehículo se usa la mitad (carga de una rueda). Se modela
la esquina DELANTERA:

    Masa suspendida (carrocería, por rueda) = 317.5  kg
    Masa no suspendida (rueda delantera)    = 35.5   kg
    Rigidez de la suspensión delantera      = 27000  N/m
    Amortiguador de la suspensión delantera = 2570   N*s/m
    Rigidez del neumático                   = 268000 N/m
    Amortiguamiento del neumático (despreciable) = 0 N*s/m

Comprobación: 4*(317.5 + 35.5) = 1412 kg, unos 155 kg más que la masa
en vacío, lo que equivale al vehículo con dos ocupantes.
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
m_carroceria = 317.5     # masa suspendida, por rueda (kg)
m_rueda = 35.5           # masa no suspendida, rueda delantera (kg)
k_neumatico = 268_000.0  # rigidez del neumático (N/m)
k_suspension = 27_000.0  # rigidez del resorte de suspensión delantera (N/m)
c_neumatico = 0.0        # amortiguamiento del neumático, despreciable (N*s/m)
c_suspension = 2570.0    # amortiguador de la suspensión delantera (N*s/m)


def crear_sistema(c2):
    """Crea el cuarto de vehículo del Civic con un amortiguador c2 (N*s/m).
    m1/k1/c1 = rueda (toca el piso); m2/k2/c2 = carrocería."""
    return SistemaVibratorio2GDL(
        m1=m_rueda, m2=m_carroceria,
        k1=k_neumatico, k2=k_suspension,
        c1=c_neumatico, c2=c2,
    )


def modos_amortiguados(sis):
    """Frecuencia amortiguada (Hz) y razón de amortiguamiento de cada
    modo, a partir de los autovalores de la matriz de estado
    A = [[0, I], [-M^-1 K, -M^-1 C]]. Devuelve una lista ordenada de
    menor a mayor frecuencia con tuplas (f_d, zeta)."""
    Minv = np.linalg.inv(sis.M)
    A = np.block([[np.zeros((2, 2)), np.eye(2)],
                  [-Minv @ sis.K, -Minv @ sis.C]])
    lam = np.linalg.eigvals(A)
    lam = sorted(lam[np.imag(lam) > 0], key=abs)
    return [(np.imag(l) / (2 * np.pi), -np.real(l) / abs(l)) for l in lam]


sistema = crear_sistema(c_suspension)
sol = Solucionador(sistema)

w1, w2, modo1, modo2 = sistema.frecuencias_naturales_y_modos()
f1, f2 = w1 / (2 * np.pi), w2 / (2 * np.pi)
(fd1, zeta1), (fd2, zeta2) = modos_amortiguados(sistema)

# Aproximación de 1 GDL de la carrocería (ignora el neumático), solo
# como referencia.
wn_aprox = np.sqrt(k_suspension / m_carroceria)
zeta_aprox = c_suspension / (2 * np.sqrt(k_suspension * m_carroceria))

dentro = 1.0 <= f1 <= 1.5 and 0.2 <= zeta1 <= 0.4

print("=" * 70)
print("1) PARÁMETROS CARACTERÍSTICOS DE LA SUSPENSIÓN (Honda Civic 2017)")
print("=" * 70)
print(f"Modo 1 (rebote de la carrocería): w1 = {w1:.3f} rad/s -> f1 = {f1:.2f} Hz; "
      f"amortiguado: {fd1:.2f} Hz, zeta = {zeta1:.2f}")
print(f"   vector propio [rueda, carrocería] = "
      f"{np.round(modo1 / np.max(np.abs(modo1)), 2)}")
print(f"Modo 2 (salto de la rueda):       w2 = {w2:.3f} rad/s -> f2 = {f2:.2f} Hz; "
      f"amortiguado: {fd2:.2f} Hz, zeta = {zeta2:.2f}")
print(f"   vector propio [rueda, carrocería] = "
      f"{np.round(modo2 / np.max(np.abs(modo2)), 2)}")
print(f"Aproximación 1 GDL de la carrocería (m2-k2-c2): "
      f"fn = {wn_aprox/2/np.pi:.2f} Hz, zeta = {zeta_aprox:.2f}")
print(
    "Discusión: los valores típicos de confort son fn entre 1 y 1.5 Hz y "
    "zeta entre 0.2 y 0.4. El modo de la carrocería ({:.2f} Hz, zeta = "
    "{:.2f}) ".format(f1, zeta1)
    + ("SÍ está" if dentro else "NO está completamente")
    + " dentro del rango de confort. El modo de la rueda (~{:.1f} Hz) "
    "es el salto de la rueda sobre el neumático ('wheel hop').".format(f2)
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
    """Derivada temporal del perfil del reductor, dy/dt (m/s)."""
    t_d = L / V
    dy = np.where(
        (np.asarray(t) >= 0) & (np.asarray(t) <= t_d),
        h * (np.pi / t_d) * np.cos(np.pi * t / t_d),
        0.0,
    )
    return dy


def simular_perfil(sis, y_func, ydot_func, t_sim, n=8000):
    """Simula el sistema de 2 GDL con un perfil de carretera y(t)
    aplicado a través de k1, c1 (rueda apoyada sobre el camino, que es
    la masa 1 en la convención de esta clase). Devuelve t, x_rueda,
    x_carroceria y v_carroceria."""
    sol_local = Solucionador(sis)
    t = np.linspace(0, t_sim, n)
    F1_func = lambda tt: sis.k1 * y_func(tt) + sis.c1 * ydot_func(tt)
    x_rueda, x_carroceria, v_rueda, v_carroceria = sol_local.numerica_2gdl(
        t, x0=[0, 0], v0=[0, 0], F1_func=F1_func
    )
    return t, x_rueda, x_carroceria, v_carroceria


def respuesta_reductor(sis, V_kmh):
    """Simula el paso por el reductor a V_kmh y devuelve la respuesta y
    sus valores máximos (desplazamiento en m y aceleración en m/s^2 de
    la carrocería; la aceleración se estima por diferencias finitas de
    la velocidad)."""
    V = V_kmh / 3.6
    t, x_r, x_c, v_c = simular_perfil(
        sis,
        lambda tt: perfil_reductor(tt, V),
        lambda tt: derivada_y(tt, V),
        t_sim=3.0,
    )
    a_c = np.gradient(v_c, t)
    return t, x_r, x_c, np.max(np.abs(x_c)), np.max(np.abs(a_c))


V_bache_kmh = 20.0
t_b, x_rueda_b, x_carr_b, xmax_b, amax_b = respuesta_reductor(sistema, V_bache_kmh)

print("\n" + "=" * 70)
print("2) PASO POR UN REDUCTOR DE VELOCIDAD (8 cm de alto, 0.5 m de largo)")
print("=" * 70)
print(f"Velocidad de paso: {V_bache_kmh:.0f} km/h")
print(f"Desplazamiento máximo de la carrocería: {xmax_b*100:.2f} cm")
print(f"Aceleración vertical máxima de la carrocería (diferencias finitas): "
      f"{amax_b:.1f} m/s^2")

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


def barrido(sis, velocidades_kmh):
    """Amplitud estacionaria de la carrocería (m) para cada velocidad."""
    return np.array([
        amplitud_estacionaria_carroceria(sis, 2 * np.pi * (V / 3.6) / lam, Y_onda)
        for V in velocidades_kmh
    ])


lam = 6.0      # longitud de onda típica de una carretera ondulada, en metros
Y_onda = 0.01  # amplitud del perfil ondulado, 1 cm

velocidades_kmh = np.linspace(5, 150, 2901)
amplitudes_carr = barrido(sistema, velocidades_kmh)
idx_max = np.argmax(amplitudes_carr)
V_critica = velocidades_kmh[idx_max]

# Verificación puntual con una simulación en el tiempo en la velocidad
# crítica encontrada, dejando decaer bien el transitorio (muchos
# periodos y se descarta el primer 70% para medir solo el régimen
# estacionario).
w_critica = 2 * np.pi * (V_critica / 3.6) / lam
t_chk = np.linspace(0, 60 * (2 * np.pi / w_critica), 6000)
F1_chk = lambda tt: (sistema.k1 * Y_onda * np.sin(w_critica * tt)
                     + sistema.c1 * Y_onda * w_critica * np.cos(w_critica * tt))
x_rueda_chk, x_carr_chk, _, _ = sol.numerica_2gdl(t_chk, x0=[0, 0], v0=[0, 0], F1_func=F1_chk)
amplitud_chk = np.max(np.abs(x_carr_chk[int(0.7 * len(t_chk)):]))

print("\n" + "=" * 70)
print("3) BARRIDO DE VELOCIDAD SOBRE CARRETERA ONDULADA (λ = {:.1f} m)".format(lam))
print("=" * 70)
print(f"Velocidad crítica de resonancia (amplitud máxima de la carrocería): "
      f"{V_critica:.1f} km/h")
print(f"Estimación con la frecuencia amortiguada del modo 1: "
      f"V = f_d*λ = {fd1 * lam * 3.6:.1f} km/h")
print(f"Amplitud de la carrocería en resonancia (solución en frecuencia): "
      f"{amplitudes_carr[idx_max]*100:.2f} cm (amplitud del camino: {Y_onda*100:.1f} cm)")
print(f"Verificación con simulación en el tiempo en régimen estacionario: "
      f"{amplitud_chk*100:.2f} cm (debe ser muy parecida a la anterior)")

# ---------------------------------------------------------------------
# 4) Propuesta de mejora: amortiguador más suave
# ---------------------------------------------------------------------
# El zeta de fábrica (~0.39) está en el borde superior del rango de
# confort. Se propone bajar c2 para llevarlo al centro del rango
# (~0.30) y transmitir menos vibración a velocidades de carretera.
c2_mejorado = 2000.0
sistema_mejorado = crear_sistema(c2_mejorado)
(fd1_m, zeta1_m), _ = modos_amortiguados(sistema_mejorado)
amplitudes_mejorado = barrido(sistema_mejorado, velocidades_kmh)
_, _, x_carr_bm, xmax_bm, amax_bm = respuesta_reductor(sistema_mejorado, V_bache_kmh)

print("\n" + "=" * 70)
print("4) PROPUESTA DE MEJORA: amortiguador de {:.0f} a {:.0f} N·s/m".format(
    c_suspension, c2_mejorado))
print("=" * 70)
print(f"Modo de la carrocería: zeta pasa de {zeta1:.2f} a {zeta1_m:.2f} "
      f"(frecuencia amortiguada {fd1_m:.2f} Hz)")
print("Amplitud de la carrocería en carretera ondulada (cm):")
print(f"{'V (km/h)':>10} {'original':>10} {'propuesta':>10} {'cambio':>8}")
for V in [20, V_critica, 40, 60, 80, 100, 150]:
    a0 = amplitud_estacionaria_carroceria(sistema, 2 * np.pi * (V / 3.6) / lam, Y_onda)
    a1 = amplitud_estacionaria_carroceria(sistema_mejorado, 2 * np.pi * (V / 3.6) / lam, Y_onda)
    print(f"{V:>10.1f} {a0*100:>10.2f} {a1*100:>10.2f} {100*(a1/a0-1):>+7.0f}%")
print(f"Reductor a {V_bache_kmh:.0f} km/h: desplazamiento máximo {xmax_b*100:.2f} -> "
      f"{xmax_bm*100:.2f} cm; aceleración máxima {amax_b:.1f} -> {amax_bm:.1f} m/s^2 "
      f"({100*(amax_bm/amax_b-1):+.0f} %)")
print("Compromiso: el amortiguador más suave mejora el confort a velocidades "
      "altas y en el reductor, pero aumenta la amplitud en la resonancia.")

# ---------------------------------------------------------------------
# Gráficas del caso de estudio (se guardan como PNG para el informe)
# ---------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))

y_b = perfil_reductor(t_b, V_bache_kmh / 3.6)
axs[0].plot(t_b, y_b * 100, "k:", label="Perfil del reductor")
axs[0].plot(t_b, x_rueda_b * 100, color="0.55", lw=1, label="Rueda $x_1$")
axs[0].plot(t_b, x_carr_b * 100, "k", lw=1.6, label="Carrocería $x_2$")
axs[0].set_xlabel("t (s)"); axs[0].set_ylabel("Desplazamiento (cm)")
axs[0].set_title(f"Reductor de velocidad a {V_bache_kmh:.0f} km/h")
axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)

axs[1].plot(velocidades_kmh, amplitudes_carr * 100, "k", lw=1.6,
            label=f"$c_2={c_suspension:.0f}$ N·s/m (original)")
axs[1].plot(velocidades_kmh, amplitudes_mejorado * 100, "k--", lw=1.4,
            label=f"$c_2={c2_mejorado:.0f}$ N·s/m (propuesta)")
axs[1].axhline(Y_onda * 100, color="0.5", ls=":", lw=1, label="Amplitud del camino")
axs[1].set_xlabel("V (km/h)"); axs[1].set_ylabel("Amplitud carrocería (cm)")
axs[1].set_title(f"Carretera ondulada, $\\lambda$={lam:.0f} m, Y={Y_onda*100:.0f} cm")
axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)

etiquetas = ["Rueda", "Carrocería"]
ancho = 0.35
pos = np.arange(2)
axs[2].bar(pos - ancho / 2, modo1 / np.max(np.abs(modo1)), ancho, color="0.3",
           edgecolor="k", label=f"Modo 1 ({f1:.2f} Hz)")
axs[2].bar(pos + ancho / 2, modo2 / np.max(np.abs(modo2)), ancho, color="0.8",
           edgecolor="k", hatch="//", label=f"Modo 2 ({f2:.2f} Hz)")
axs[2].axhline(0, color="k", lw=0.8)
axs[2].set_xticks(pos); axs[2].set_xticklabels(etiquetas)
axs[2].set_title("Modos normalizados")
axs[2].legend(fontsize=8); axs[2].grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig("caso_estudio_suspension.png", dpi=200, bbox_inches="tight")
print("\nGráficas guardadas en: caso_estudio_suspension.png")
