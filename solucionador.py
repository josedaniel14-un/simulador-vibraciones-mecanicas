"""
solucionador.py
================

Clase Solucionador: encapsula la solución NUMÉRICA (con
scipy.integrate.solve_ivp y, opcionalmente, un RK4 propio) y la
solución ANALÍTICA de los sistemas definidos en modelo.py, además de
la verificación entre ambas (RMSE).

No depende de Tkinter ni de Matplotlib: solo de numpy y scipy, por lo
que puede probarse desde la consola.
"""

import numpy as np
from scipy.integrate import solve_ivp

from modelo import SistemaVibratorio, SistemaVibratorio2GDL


class Solucionador:
    """Resuelve y verifica la respuesta de un SistemaVibratorio
    (1 GDL) o SistemaVibratorio2GDL."""

    def __init__(self, sistema):
        self.sistema = sistema

    # ------------------------------------------------------------------
    # 1 GDL — vibración libre
    # ------------------------------------------------------------------
    def analitica_libre(self, t, x0: float, v0: float):
        """Solución analítica x(t) de vibración libre (sección 1.3),
        válida para cualquier valor de zeta (sub, crítico o sobre)."""
        s = self.sistema
        t = np.asarray(t, dtype=float)
        wn, z = s.wn, s.zeta

        if np.isclose(z, 0.0):
            return x0 * np.cos(wn * t) + (v0 / wn) * np.sin(wn * t)

        if z < 1.0:
            wd = s.wd
            return np.exp(-z * wn * t) * (
                x0 * np.cos(wd * t) + ((v0 + z * wn * x0) / wd) * np.sin(wd * t)
            )
        elif np.isclose(z, 1.0):
            return (x0 + (v0 + wn * x0) * t) * np.exp(-wn * t)
        else:
            r1 = -z * wn + wn * np.sqrt(z ** 2 - 1)
            r2 = -z * wn - wn * np.sqrt(z ** 2 - 1)
            C1 = (v0 - r2 * x0) / (r1 - r2)
            C2 = (r1 * x0 - v0) / (r1 - r2)
            return C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)

    def numerica_libre(self, t_eval, x0: float, v0: float, metodo: str = "RK45"):
        """Solución numérica de vibración libre con solve_ivp.

        Devuelve (x, v) evaluados en t_eval.
        """
        s = self.sistema
        sol = solve_ivp(
            fun=lambda t, y: s.derivada_estado(t, y, F_func=None),
            t_span=(t_eval[0], t_eval[-1]),
            y0=[x0, v0],
            t_eval=t_eval,
            method=metodo,
            rtol=1e-8,
            atol=1e-10,
        )
        return sol.y[0], sol.y[1]

    # ------------------------------------------------------------------
    # 1 GDL — vibración forzada
    # ------------------------------------------------------------------
    def numerica_forzada(self, t_eval, x0, v0, F_func, metodo="RK45"):
        """Solución numérica (transitoria + estacionaria juntas) para
        una fuerza externa arbitraria F_func(t), con solve_ivp."""
        s = self.sistema
        sol = solve_ivp(
            fun=lambda t, y: s.derivada_estado(t, y, F_func=F_func),
            t_span=(t_eval[0], t_eval[-1]),
            y0=[x0, v0],
            t_eval=t_eval,
            method=metodo,
            rtol=1e-8,
            atol=1e-10,
        )
        return sol.y[0], sol.y[1]

    def analitica_forzada_armonica(self, t, x0, v0, F0, w):
        """Solución analítica completa (transitoria + estacionaria)
        para fuerza armónica F(t)=F0*cos(w*t), sección 1.4.

        La parte estacionaria es X*cos(w*t - phi). La parte transitoria
        se obtiene exigiendo que la suma cumpla las condiciones
        iniciales x(0)=x0, x'(0)=v0 (caso subamortiguado, zeta<1, que
        es el relevante para resonancia).
        """
        s = self.sistema
        t = np.asarray(t, dtype=float)
        wn, z, k = s.wn, s.zeta, s.k
        r = w / wn

        # Caso de resonancia exacta sin amortiguamiento (sección 1.4)
        if np.isclose(z, 0.0) and np.isclose(r, 1.0):
            xp = (F0 / (2 * s.m * wn)) * t * np.sin(wn * t)
            xh = self.analitica_libre(t, x0, v0)
            return xh + xp

        Xst = F0 / k
        X = Xst / np.sqrt((1 - r ** 2) ** 2 + (2 * z * r) ** 2)
        phi = np.arctan2(2 * z * r, 1 - r ** 2)

        # Parte estacionaria y su velocidad en t=0, para ajustar la
        # transitoria a las condiciones iniciales reales.
        xp = lambda tt: X * np.cos(w * tt - phi)
        xp0 = X * np.cos(-phi)
        vp0 = -w * X * np.sin(-phi)

        x0_h = x0 - xp0
        v0_h = v0 - vp0
        xh = self.analitica_libre(t, x0_h, v0_h)
        return xh + xp(t)

    def curva_respuesta_frecuencia(self, r_max=3.0, n=400, zetas=None):
        """Devuelve (r, {zeta: M(r)}) para graficar M contra r."""
        s = self.sistema
        r = np.linspace(1e-3, r_max, n)
        if zetas is None:
            zetas = [s.zeta]
        curvas = {}
        z_actual = s.zeta
        for z in zetas:
            s.c = 2 * z * np.sqrt(s.k * s.m)  # fuerza zeta temporalmente
            curvas[z] = s.factor_amplificacion(r)
        s.c = z_actual * s.c_critico
        return r, curvas

    def curva_transmisibilidad(self, r_max=3.0, n=400):
        """Devuelve (r, TR(r)) con el zeta actual del sistema."""
        s = self.sistema
        r = np.linspace(1e-3, r_max, n)
        return r, s.transmisibilidad(r)

    # ------------------------------------------------------------------
    # RK4 propio (sección 1.8), para comparar con solve_ivp
    # ------------------------------------------------------------------
    @staticmethod
    def rk4_propio(f, t_eval, y0):
        """Integra dy/dt = f(t, y) con Runge-Kutta de 4º orden, paso
        fijo igual al espaciamiento de t_eval.

        f debe aceptar (t, y) y devolver una lista/array del mismo
        tamaño que y0. Devuelve un arreglo (len(t_eval), len(y0)).
        """
        t_eval = np.asarray(t_eval, dtype=float)
        n = len(t_eval)
        y0 = np.asarray(y0, dtype=float)
        Y = np.zeros((n, len(y0)))
        Y[0] = y0
        for i in range(n - 1):
            t_i = t_eval[i]
            h = t_eval[i + 1] - t_i
            y_i = Y[i]
            k1 = np.asarray(f(t_i, y_i))
            k2 = np.asarray(f(t_i + h / 2, y_i + h / 2 * k1))
            k3 = np.asarray(f(t_i + h / 2, y_i + h / 2 * k2))
            k4 = np.asarray(f(t_i + h, y_i + h * k3))
            Y[i + 1] = y_i + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return Y

    def rk4_libre(self, t_eval, x0, v0):
        """Resuelve vibración libre con el RK4 propio. Devuelve (x, v)."""
        s = self.sistema
        Y = self.rk4_propio(
            lambda t, y: s.derivada_estado(t, y, F_func=None), t_eval, [x0, v0]
        )
        return Y[:, 0], Y[:, 1]

    # ------------------------------------------------------------------
    # 2 GDL
    # ------------------------------------------------------------------
    def numerica_2gdl(self, t_eval, x0, v0, F1_func=None, F2_func=None, metodo="RK45"):
        """Resuelve el sistema de 2 GDL con solve_ivp.

        x0, v0: arreglos [x1_0, x2_0], [v1_0, v2_0].
        Devuelve (x1, x2, v1, v2).
        """
        s = self.sistema
        assert isinstance(s, SistemaVibratorio2GDL)
        y0 = [x0[0], x0[1], v0[0], v0[1]]
        sol = solve_ivp(
            fun=lambda t, y: s.derivada_estado(t, y, F1_func=F1_func, F2_func=F2_func),
            t_span=(t_eval[0], t_eval[-1]),
            y0=y0,
            t_eval=t_eval,
            method=metodo,
            rtol=1e-8,
            atol=1e-10,
        )
        return sol.y[0], sol.y[1], sol.y[2], sol.y[3]

    # ------------------------------------------------------------------
    # Verificación numérica vs. analítica
    # ------------------------------------------------------------------
    @staticmethod
    def rmse(x_num, x_an):
        """Raíz del error cuadrático medio entre dos series del mismo
        tamaño."""
        x_num = np.asarray(x_num, dtype=float)
        x_an = np.asarray(x_an, dtype=float)
        return float(np.sqrt(np.mean((x_num - x_an) ** 2)))
