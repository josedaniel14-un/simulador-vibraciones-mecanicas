"""
modelo.py
=========

Modelo físico de los sistemas de vibraciones mecánicas usados en el
simulador. Contiene las clases:

- SistemaVibratorio: sistema masa-resorte-amortiguador de 1 grado de
  libertad (GDL), con vibración libre y forzada (fuerza armónica,
  desbalance rotatorio, movimiento de la base).
- SistemaVibratorio2GDL: subclase que añade una segunda masa, para el
  modelo de "cuarto de vehículo" (suspensión).

Estas clases son puramente físicas/matemáticas: no importan nada de
Tkinter ni de Matplotlib, por lo que pueden usarse desde la consola,
desde pruebas automáticas o desde un script de caso de estudio sin
necesidad de abrir ninguna ventana.
"""

import numpy as np


class ParametrosInvalidosError(ValueError):
    """Se lanza cuando los parámetros físicos no tienen sentido
    (por ejemplo masa negativa o rigidez cero)."""
    pass


class SistemaVibratorio:
    """Sistema de 1 grado de libertad: masa m, rigidez k, amortiguamiento c.

    La ecuación de movimiento es:
        m*x'' + c*x' + k*x = F(t)

    Parameters
    ----------
    m : float
        Masa en kg. Debe ser > 0.
    k : float
        Rigidez del resorte en N/m. Debe ser > 0.
    c : float
        Coeficiente de amortiguamiento viscoso en N*s/m. Debe ser >= 0.
    """

    def __init__(self, m: float, k: float, c: float):
        self.validar_parametros(m, k, c)
        self.m = float(m)
        self.k = float(k)
        self.c = float(c)

    # ------------------------------------------------------------------
    # Validación
    # ------------------------------------------------------------------
    @staticmethod
    def validar_parametros(m, k, c):
        """Valida que m, k y c sean numéricos y físicamente posibles.

        Lanza ParametrosInvalidosError si no lo son. Esta función no
        depende de Tkinter: la interfaz la llama y traduce la
        excepción en un messagebox, pero la clase del modelo puede
        usarse igual desde la consola.
        """
        for nombre, valor in (("m", m), ("k", k), ("c", c)):
            try:
                float(valor)
            except (TypeError, ValueError):
                raise ParametrosInvalidosError(
                    f"El parámetro '{nombre}' debe ser un número, se recibió: {valor!r}"
                )
        if float(m) <= 0:
            raise ParametrosInvalidosError("La masa m debe ser mayor que 0 kg.")
        if float(k) <= 0:
            raise ParametrosInvalidosError("La rigidez k debe ser mayor que 0 N/m.")
        if float(c) < 0:
            raise ParametrosInvalidosError("El amortiguamiento c no puede ser negativo.")

    # ------------------------------------------------------------------
    # Parámetros característicos (sección 1.2 del enunciado)
    # ------------------------------------------------------------------
    @property
    def wn(self) -> float:
        """Frecuencia natural no amortiguada, rad/s: wn = sqrt(k/m)."""
        return np.sqrt(self.k / self.m)

    @property
    def fn(self) -> float:
        """Frecuencia natural en Hz: fn = wn / (2*pi)."""
        return self.wn / (2 * np.pi)

    @property
    def Tn(self) -> float:
        """Periodo natural en segundos: Tn = 1/fn."""
        return 1.0 / self.fn

    @property
    def c_critico(self) -> float:
        """Amortiguamiento crítico: cc = 2*sqrt(k*m) = 2*m*wn."""
        return 2 * np.sqrt(self.k * self.m)

    @property
    def zeta(self) -> float:
        """Razón de amortiguamiento (adimensional): zeta = c/cc."""
        return self.c / self.c_critico

    def tipo_amortiguamiento(self) -> str:
        """Clasifica el sistema según zeta: 'subamortiguado',
        'criticamente amortiguado' o 'sobreamortiguado'."""
        z = self.zeta
        if np.isclose(z, 1.0, atol=1e-6):
            return "criticamente amortiguado"
        elif z < 1.0:
            return "subamortiguado"
        else:
            return "sobreamortiguado"

    @property
    def wd(self) -> float:
        """Frecuencia amortiguada, rad/s (solo tiene sentido físico si
        zeta < 1; en ese caso wd = wn*sqrt(1-zeta^2))."""
        z = self.zeta
        if z >= 1.0:
            return 0.0
        return self.wn * np.sqrt(1 - z ** 2)

    # ------------------------------------------------------------------
    # Fuerzas externas (vibración forzada, sección 1.4 y 1.5)
    # ------------------------------------------------------------------
    def fuerza_armonica(self, t, F0: float, w: float):
        """F(t) = F0*cos(w*t): fuerza armónica directamente aplicada."""
        return F0 * np.cos(w * t)

    def fuerza_desbalance(self, t, m0: float, e: float, w: float):
        """F(t) = m0*e*w^2*sin(w*t): desbalance rotatorio (máquina con
        masa excéntrica m0 a distancia e del eje, girando a w rad/s)."""
        return m0 * e * (w ** 2) * np.sin(w * t)

    def fuerza_equivalente_base(self, t, Y: float, w: float):
        """Fuerza equivalente de excitación por la base y(t)=Y*sin(w*t):
        F_eq(t) = c*y'(t) + k*y(t), que entra al lado derecho de
        m*x'' + c*x' + k*x = c*y' + k*y.
        """
        y = Y * np.sin(w * t)
        ydot = Y * w * np.cos(w * t)
        return self.c * ydot + self.k * y

    # ------------------------------------------------------------------
    # Espacio de estados (sección 1.8): y = [x, x']
    # ------------------------------------------------------------------
    def derivada_estado(self, t, y, F_func=None):
        """Devuelve dy/dt = [x', x''] para el sistema de 1 GDL.

        F_func: función F(t) -> fuerza externa en N (o None para
        vibración libre).
        """
        x, v = y
        F = F_func(t) if F_func is not None else 0.0
        a = (F - self.c * v - self.k * x) / self.m
        return [v, a]

    # ------------------------------------------------------------------
    # Energía (sección 1.6)
    # ------------------------------------------------------------------
    def energia(self, x, v):
        """Devuelve (Ec, Ep, E) para arreglos de posición x y velocidad v.

        Ec = 1/2 m v^2  (cinética)
        Ep = 1/2 k x^2  (potencial elástica)
        E  = Ec + Ep
        """
        x = np.asarray(x, dtype=float)
        v = np.asarray(v, dtype=float)
        Ec = 0.5 * self.m * v ** 2
        Ep = 0.5 * self.k * x ** 2
        return Ec, Ep, Ec + Ep

    # ------------------------------------------------------------------
    # Parámetros adimensionales de vibración forzada (sección 1.4/1.5)
    # ------------------------------------------------------------------
    def razon_frecuencias(self, w: float) -> float:
        """r = w/wn."""
        return w / self.wn

    def factor_amplificacion(self, r):
        """M(r) = 1/sqrt((1-r^2)^2 + (2*zeta*r)^2)."""
        r = np.asarray(r, dtype=float)
        z = self.zeta
        return 1.0 / np.sqrt((1 - r ** 2) ** 2 + (2 * z * r) ** 2)

    def transmisibilidad(self, r):
        """TR(r) = sqrt(1+(2*zeta*r)^2) / sqrt((1-r^2)^2 + (2*zeta*r)^2)."""
        r = np.asarray(r, dtype=float)
        z = self.zeta
        num = np.sqrt(1 + (2 * z * r) ** 2)
        den = np.sqrt((1 - r ** 2) ** 2 + (2 * z * r) ** 2)
        return num / den

    def angulo_fase(self, r):
        """phi(r) en [0, pi], usando arctan2 para el cuadrante correcto."""
        r = np.asarray(r, dtype=float)
        z = self.zeta
        return np.arctan2(2 * z * r, 1 - r ** 2)

    # ------------------------------------------------------------------
    # Decremento logarítmico (identificación de zeta a partir de datos)
    # ------------------------------------------------------------------
    @staticmethod
    def zeta_por_decremento_logaritmico(x1: float, x2: float) -> float:
        """Estima zeta a partir de dos picos consecutivos x1 y x2 de una
        respuesta subamortiguada medida experimentalmente."""
        if x1 <= 0 or x2 <= 0:
            raise ParametrosInvalidosError(
                "Los picos x1 y x2 deben ser amplitudes positivas."
            )
        delta = np.log(x1 / x2)
        return delta / np.sqrt(4 * np.pi ** 2 + delta ** 2)


class SistemaVibratorio2GDL(SistemaVibratorio):
    """Sistema de 2 grados de libertad: modelo de "cuarto de vehículo".

    Las ecuaciones se escriben exactamente como en la sección 1.7 del
    enunciado: la masa 1 (x1) está unida DIRECTAMENTE al soporte fijo
    por k1, c1, y la masa 2 (x2) cuelga de la masa 1 a través de k2,
    c2 (no toca el soporte fijo directamente). Por eso, al aplicar este
    modelo al "cuarto de vehículo":

        m1, k1, c1  ->  masa NO suspendida (rueda) + neumático, que es
                        la que está en contacto con el camino.
        m2, k2, c2  ->  masa SUSPENDIDA (carrocería) + resorte y
                        amortiguador de la suspensión, que cuelga de
                        la rueda.

    Una excitación del camino y(t) (bache, carretera ondulada) entra
    como fuerza equivalente F1 = k1*y + c1*y' sobre la ecuación de la
    masa 1 (la rueda), igual que la "excitación por la base" de la
    sección 1.4 para 1 GDL.

    Hereda de SistemaVibratorio para reutilizar validación y utilidades,
    pero reemplaza las propiedades que no tienen sentido para un solo
    grado de libertad (wn, zeta, etc. se definen aquí para el par de
    masas en las propiedades w1/w2 y las razones de amortiguamiento
    modales zeta1/zeta2 no se calculan en forma cerrada porque el
    sistema no está, en general, clásicamente amortiguado; se dejan
    para el amortiguamiento proporcional si se requiere).
    """

    def __init__(self, m1, m2, k1, k2, c1, c2):
        for nombre, valor in (("m1", m1), ("m2", m2)):
            if valor is None or float(valor) <= 0:
                raise ParametrosInvalidosError(f"La masa {nombre} debe ser > 0 kg.")
        for nombre, valor in (("k1", k1), ("k2", k2)):
            if valor is None or float(valor) <= 0:
                raise ParametrosInvalidosError(f"La rigidez {nombre} debe ser > 0 N/m.")
        for nombre, valor in (("c1", c1), ("c2", c2)):
            if valor is None or float(valor) < 0:
                raise ParametrosInvalidosError(f"El amortiguamiento {nombre} no puede ser negativo.")

        self.m1, self.m2 = float(m1), float(m2)
        self.k1, self.k2 = float(k1), float(k2)
        self.c1, self.c2 = float(c1), float(c2)

        # No llamamos a super().__init__ porque los atributos m,k,c de
        # 1 GDL no aplican directamente; en su lugar exponemos las
        # matrices del sistema.

    @property
    def M(self):
        """Matriz de masa 2x2."""
        return np.array([[self.m1, 0.0], [0.0, self.m2]])

    @property
    def K(self):
        """Matriz de rigidez 2x2."""
        k1, k2 = self.k1, self.k2
        return np.array([[k1 + k2, -k2], [-k2, k2]])

    @property
    def C(self):
        """Matriz de amortiguamiento 2x2."""
        c1, c2 = self.c1, self.c2
        return np.array([[c1 + c2, -c2], [-c2, c2]])

    def frecuencias_naturales_y_modos(self):
        """Resuelve el problema de valores propios (K - w^2 M) phi = 0
        con scipy.linalg.eigh(K, M) y devuelve (w1, w2, modo1, modo2)
        ordenados de menor a mayor frecuencia."""
        from scipy.linalg import eigh
        valores, vectores = eigh(self.K, self.M)
        # valores son w^2 (pueden tener un pequeño residuo numérico negativo)
        valores = np.clip(valores, 0, None)
        w = np.sqrt(valores)
        orden = np.argsort(w)
        w = w[orden]
        modos = vectores[:, orden]
        return w[0], w[1], modos[:, 0], modos[:, 1]

    def derivada_estado(self, t, y, F1_func=None, F2_func=None):
        """y = [x1, x2, x1', x2']. Devuelve dy/dt usando
        y' = [0 I; -M^-1 K  -M^-1 C] y + [0; M^-1 F(t)]."""
        x1, x2, v1, v2 = y
        F1 = F1_func(t) if F1_func is not None else 0.0
        F2 = F2_func(t) if F2_func is not None else 0.0
        F = np.array([F1, F2])
        x = np.array([x1, x2])
        v = np.array([v1, v2])
        Minv = np.linalg.inv(self.M)
        a = Minv @ (F - self.C @ v - self.K @ x)
        return [v1, v2, a[0], a[1]]

    def energia(self, x1, x2, v1, v2):
        """Energía total del sistema de 2 GDL (cinética + potencial de
        ambos resortes)."""
        x1 = np.asarray(x1, dtype=float)
        x2 = np.asarray(x2, dtype=float)
        v1 = np.asarray(v1, dtype=float)
        v2 = np.asarray(v2, dtype=float)
        Ec = 0.5 * self.m1 * v1 ** 2 + 0.5 * self.m2 * v2 ** 2
        Ep = 0.5 * self.k1 * x2 ** 2 + 0.5 * self.k2 * (x1 - x2) ** 2
        return Ec, Ep, Ec + Ep
