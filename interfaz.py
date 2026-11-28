"""
interfaz.py
===========

Clase VentanaPrincipal: la interfaz gráfica del simulador, construida
con Tkinter/ttk. Usa las clases SistemaVibratorio, SistemaVibratorio2GDL
(modelo.py) y Solucionador (solucionador.py) para calcular todo lo que
se muestra; esta clase solo se encarga de pedir datos, mostrar
resultados y gráficas, y exportar archivos.

Para ejecutar la aplicación:  python main.py
"""

import os
import csv
import datetime

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from modelo import SistemaVibratorio, SistemaVibratorio2GDL, ParametrosInvalidosError
from solucionador import Solucionador


# ==========================================================================
# Utilidades comunes
# ==========================================================================
def leer_float(entry: tk.Entry, nombre: str) -> float:
    """Lee el texto de un Entry y lo convierte a float. Lanza
    ParametrosInvalidosError con un mensaje claro si no es un número."""
    texto = entry.get().strip().replace(",", ".")
    try:
        return float(texto)
    except ValueError:
        raise ParametrosInvalidosError(
            f"El campo '{nombre}' debe ser un número válido (se recibió: '{texto}')."
        )


class PanelGrafico:
    """Envuelve una Figure de Matplotlib incrustada en un Frame de
    Tkinter, con su barra de navegación (zoom, guardar, etc.)."""

    def __init__(self, master, nfilas=1, ncolumnas=1, figsize=(6, 6)):
        self.frame = ttk.Frame(master)
        self.fig = Figure(figsize=figsize, dpi=100)
        self.axes = self.fig.subplots(nfilas, ncolumnas)
        if not isinstance(self.axes, np.ndarray):
            self.axes = np.array([self.axes])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.draw()

    def limpiar(self):
        for ax in self.axes.flat:
            ax.clear()
        self.canvas.draw()

    def redibujar(self):
        self.fig.tight_layout()
        self.canvas.draw()

    def exportar_png(self, ruta: str):
        self.fig.savefig(ruta, dpi=200, bbox_inches="tight")


# ==========================================================================
# Ventana principal
# ==========================================================================
class VentanaPrincipal(tk.Tk):
    """Ventana principal de la aplicación: menú, pestañas (Notebook) y
    las tres pestañas/módulos pedidos en el enunciado."""

    def __init__(self):
        super().__init__()
        self.title("Simulador de Vibraciones Mecánicas")
        self.geometry("1300x800")
        self.minsize(1000, 650)

        # Memoria de resultados de la última simulación de cada módulo,
        # para poder exportarlos a CSV / PNG y para superponer curvas.
        self._historial_m1 = []  # lista de dicts {etiqueta, t, x, v, E}
        self._historial_m2 = []
        self._resultado_m3 = None

        self._construir_menu()

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab1 = ttk.Frame(self.notebook)
        self.tab2 = ttk.Frame(self.notebook)
        self.tab3 = ttk.Frame(self.notebook)
        self.notebook.add(self.tab1, text="Módulo 1: Vibración libre (1 GDL)")
        self.notebook.add(self.tab2, text="Módulo 2: Vibración forzada (1 GDL)")
        self.notebook.add(self.tab3, text="Módulo 3: Sistema 2 GDL (1/4 de vehículo)")

        self._construir_modulo1(self.tab1)
        self._construir_modulo2(self.tab2)
        self._construir_modulo3(self.tab3)

    # ----------------------------------------------------------------
    # Menú
    # ----------------------------------------------------------------
    def _construir_menu(self):
        barra = tk.Menu(self)

        menu_archivo = tk.Menu(barra, tearoff=0)
        menu_archivo.add_command(label="Guardar resultados (CSV)...", command=self._guardar_resultados_actuales)
        menu_archivo.add_separator()
        menu_archivo.add_command(label="Salir", command=self.destroy)
        barra.add_cascade(label="Archivo", menu=menu_archivo)

        menu_ayuda = tk.Menu(barra, tearoff=0)
        menu_ayuda.add_command(label="Instrucciones de uso", command=self._mostrar_instrucciones)
        menu_ayuda.add_command(label="Acerca de", command=self._mostrar_acerca_de)
        barra.add_cascade(label="Ayuda", menu=menu_ayuda)

        self.config(menu=barra)

    def _guardar_resultados_actuales(self):
        """Exporta el último resultado de la pestaña actualmente visible."""
        idx = self.notebook.index(self.notebook.select())
        if idx == 0:
            self._exportar_csv_m1()
        elif idx == 1:
            self._exportar_csv_m2()
        else:
            self._exportar_csv_m3()

    def _mostrar_instrucciones(self):
        texto = (
            "1) Elija la pestaña del módulo que quiera usar.\n"
            "2) Llene los parámetros físicos en el panel izquierdo "
            "(las unidades se indican junto a cada campo).\n"
            "3) Presione 'Simular' para calcular y graficar.\n"
            "4) Presione 'Comparar' (casilla 'superponer') para "
            "añadir una simulación nueva sin borrar la anterior.\n"
            "5) Presione 'Exportar' para guardar los datos en CSV y "
            "las gráficas en PNG.\n"
            "6) Presione 'Limpiar' para borrar las gráficas y empezar "
            "de nuevo.\n\n"
            "Si un campo no es un número válido, o los parámetros no "
            "son físicamente posibles (masa o rigidez <= 0, "
            "amortiguamiento negativo), aparecerá un mensaje de error "
            "y la aplicación seguirá funcionando."
        )
        messagebox.showinfo("Instrucciones de uso", texto)

    def _mostrar_acerca_de(self):
        messagebox.showinfo(
            "Acerca de",
            "Simulador de Vibraciones Mecánicas\n"
            "Trabajo de Programación para Ingenieros\n"
            "Departamento de Ingeniería Mecánica\n"
            "Universidad de Córdoba\n\n"
            "Construido con Python, Tkinter, NumPy, SciPy y Matplotlib."
        )

    # ==================================================================
    # MÓDULO 1: Vibración libre (1 GDL)
    # ==================================================================
    def _construir_modulo1(self, master):
        panel = ttk.Frame(master, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        graficas = ttk.Frame(master, padding=10)
        graficas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(panel, text="Parámetros físicos", font=("", 11, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )

        self.m1_m = self._campo_entry(panel, 1, "Masa m (kg):", "10")
        self.m1_k = self._campo_entry(panel, 2, "Rigidez k (N/m):", "4000")

        # Radiobuttons: ingresar amortiguamiento por c o por zeta
        self.m1_modo_amort = tk.StringVar(value="c")
        ttk.Label(panel, text="Amortiguamiento por:").grid(row=3, column=0, sticky="w")
        frame_radio = ttk.Frame(panel)
        frame_radio.grid(row=3, column=1, sticky="w")
        ttk.Radiobutton(frame_radio, text="c (N·s/m)", value="c", variable=self.m1_modo_amort).pack(side=tk.LEFT)
        ttk.Radiobutton(frame_radio, text="ζ", value="zeta", variable=self.m1_modo_amort).pack(side=tk.LEFT)

        self.m1_c = self._campo_entry(panel, 4, "c (N·s/m):", "40")
        self.m1_zeta = self._campo_entry(panel, 5, "ζ (si se usa):", "0.1")

        self.m1_x0 = self._campo_entry(panel, 6, "x0 (m):", "0.05")
        self.m1_v0 = self._campo_entry(panel, 7, "v0 (m/s):", "0.0")

        ttk.Label(panel, text="Tiempo de simulación t_sim (s):").grid(row=8, column=0, sticky="w")
        self.m1_tsim = tk.DoubleVar(value=5.0)
        ttk.Scale(panel, from_=1, to=30, orient="horizontal", variable=self.m1_tsim,
                  command=lambda v: self.m1_tsim_label.config(text=f"{float(v):.1f} s")
                  ).grid(row=8, column=1, sticky="ew")
        self.m1_tsim_label = ttk.Label(panel, text="5.0 s")
        self.m1_tsim_label.grid(row=9, column=1, sticky="w")

        self.m1_comparar = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Superponer con simulación(es) anterior(es)",
                         variable=self.m1_comparar).grid(row=10, column=0, columnspan=2, sticky="w", pady=(5, 0))

        frame_botones = ttk.Frame(panel)
        frame_botones.grid(row=11, column=0, columnspan=2, pady=10, sticky="w")
        ttk.Button(frame_botones, text="Simular", command=self._simular_m1).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_botones, text="Limpiar", command=self._limpiar_m1).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_botones, text="Exportar", command=self._exportar_m1).pack(side=tk.LEFT, padx=2)

        self.m1_resultados = tk.Text(panel, width=34, height=10, state="disabled")
        self.m1_resultados.grid(row=12, column=0, columnspan=2, pady=(10, 0))

        self.m1_panel = PanelGrafico(graficas, nfilas=1, ncolumnas=3, figsize=(10, 4))
        self.m1_panel.frame.pack(fill=tk.BOTH, expand=True)
        self.m1_panel.axes[0].set_title("x(t)")
        self.m1_panel.axes[1].set_title("Diagrama de fase")
        self.m1_panel.axes[2].set_title("Energía")
        self.m1_panel.redibujar()

    def _simular_m1(self):
        try:
            m = leer_float(self.m1_m, "m")
            k = leer_float(self.m1_k, "k")
            if self.m1_modo_amort.get() == "zeta":
                zeta = leer_float(self.m1_zeta, "ζ")
                if zeta < 0:
                    raise ParametrosInvalidosError("ζ no puede ser negativo.")
                c = 2 * zeta * np.sqrt(k * m) if m > 0 and k > 0 else 0.0
            else:
                c = leer_float(self.m1_c, "c")
            x0 = leer_float(self.m1_x0, "x0")
            v0 = leer_float(self.m1_v0, "v0")
            t_sim = float(self.m1_tsim.get())

            sistema = SistemaVibratorio(m=m, k=k, c=c)
            sol = Solucionador(sistema)

            t = np.linspace(0, t_sim, max(int(400 * t_sim), 400))
            x_an = sol.analitica_libre(t, x0, v0)
            x_num, v_num = sol.numerica_libre(t, x0, v0)
            Ec, Ep, E = sistema.energia(x_num, v_num)
            rmse = sol.rmse(x_num, x_an)

            etiqueta = f"m={m:g}, k={k:g}, ζ={sistema.zeta:.3f}"
            resultado = dict(etiqueta=etiqueta, t=t, x=x_num, v=v_num, E=E, x_an=x_an)

            if not self.m1_comparar.get():
                self._historial_m1 = []
                self.m1_panel.limpiar()
            self._historial_m1.append(resultado)

            self._dibujar_m1()

            self._set_texto(
                self.m1_resultados,
                f"ωn = {sistema.wn:.4f} rad/s\n"
                f"fn = {sistema.fn:.4f} Hz\n"
                f"Tn = {sistema.Tn:.4f} s\n"
                f"ζ  = {sistema.zeta:.4f}\n"
                f"ωd = {sistema.wd:.4f} rad/s\n"
                f"Tipo: {sistema.tipo_amortiguamiento()}\n"
                f"RMSE (numérica vs analítica): {rmse:.3e} m",
            )
        except ParametrosInvalidosError as e:
            messagebox.showerror("Parámetros inválidos", str(e))
        except Exception as e:  # cualquier otro error no debe cerrar la app
            messagebox.showerror("Error inesperado", str(e))

    def _dibujar_m1(self):
        ax_x, ax_fase, ax_E = self.m1_panel.axes
        ax_x.clear(); ax_fase.clear(); ax_E.clear()
        for r in self._historial_m1:
            ax_x.plot(r["t"], r["x_an"], "--", alpha=0.6, label=f"analítica ({r['etiqueta']})")
            ax_x.plot(r["t"], r["x"], label=f"numérica ({r['etiqueta']})")
            ax_fase.plot(r["x"], r["v"], label=r["etiqueta"])
            ax_E.plot(r["t"], r["E"], label=r["etiqueta"])
        ax_x.set_xlabel("t (s)"); ax_x.set_ylabel("x (m)"); ax_x.set_title("x(t)")
        ax_fase.set_xlabel("x (m)"); ax_fase.set_ylabel("ẋ (m/s)"); ax_fase.set_title("Diagrama de fase")
        ax_E.set_xlabel("t (s)"); ax_E.set_ylabel("Energía (J)"); ax_E.set_title("Energía")
        for ax in (ax_x, ax_fase, ax_E):
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
        self.m1_panel.redibujar()

    def _limpiar_m1(self):
        self._historial_m1 = []
        self.m1_panel.limpiar()
        self._dibujar_m1()
        self._set_texto(self.m1_resultados, "")

    def _exportar_m1(self):
        self._exportar_csv_m1()
        self._exportar_png(self.m1_panel, "modulo1")

    def _exportar_csv_m1(self):
        if not self._historial_m1:
            messagebox.showwarning("Exportar", "No hay resultados del Módulo 1 para exportar todavía.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                             initialfile="modulo1_vibracion_libre.csv")
        if not ruta:
            return
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["simulacion", "tiempo_s", "desplazamiento_m", "velocidad_m_s", "energia_J"])
            for r in self._historial_m1:
                for ti, xi, vi, Ei in zip(r["t"], r["x"], r["v"], r["E"]):
                    writer.writerow([r["etiqueta"], ti, xi, vi, Ei])
        messagebox.showinfo("Exportar", f"Resultados guardados en:\n{ruta}")

    # ==================================================================
    # MÓDULO 2: Vibración forzada (1 GDL)
    # ==================================================================
    def _construir_modulo2(self, master):
        panel = ttk.Frame(master, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        graficas = ttk.Frame(master, padding=10)
        graficas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(panel, text="Parámetros físicos", font=("", 11, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )
        self.m2_m = self._campo_entry(panel, 1, "Masa m (kg):", "10")
        self.m2_k = self._campo_entry(panel, 2, "Rigidez k (N/m):", "4000")
        self.m2_c = self._campo_entry(panel, 3, "c (N·s/m):", "40")

        ttk.Label(panel, text="Tipo de excitación:").grid(row=4, column=0, sticky="w")
        self.m2_tipo = ttk.Combobox(panel, state="readonly", values=[
            "Fuerza armónica", "Desbalance rotatorio", "Movimiento de la base"
        ])
        self.m2_tipo.current(0)
        self.m2_tipo.grid(row=4, column=1, sticky="ew")

        self.m2_F0 = self._campo_entry(panel, 5, "F0 (N):", "50")
        self.m2_m0 = self._campo_entry(panel, 6, "m0 (kg, desbalance):", "0.5")
        self.m2_e = self._campo_entry(panel, 7, "e (m, excentricidad):", "0.02")
        self.m2_Y = self._campo_entry(panel, 8, "Y (m, amplitud base):", "0.01")

        ttk.Label(panel, text="Razón de frecuencias r = ω/ωn:").grid(row=9, column=0, sticky="w")
        self.m2_r = tk.DoubleVar(value=1.0)
        ttk.Scale(panel, from_=0.05, to=3.0, orient="horizontal", variable=self.m2_r,
                  command=lambda v: self.m2_r_label.config(text=f"{float(v):.2f}")
                  ).grid(row=9, column=1, sticky="ew")
        self.m2_r_label = ttk.Label(panel, text="1.00")
        self.m2_r_label.grid(row=10, column=1, sticky="w")

        self.m2_x0 = self._campo_entry(panel, 11, "x0 (m):", "0.0")
        self.m2_v0 = self._campo_entry(panel, 12, "v0 (m/s):", "0.0")
        self.m2_tsim = self._campo_entry(panel, 13, "t_sim (s):", "10")

        self.m2_comparar = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Superponer con simulación(es) anterior(es)",
                         variable=self.m2_comparar).grid(row=14, column=0, columnspan=2, sticky="w", pady=(5, 0))

        frame_botones = ttk.Frame(panel)
        frame_botones.grid(row=15, column=0, columnspan=2, pady=10, sticky="w")
        ttk.Button(frame_botones, text="Simular", command=self._simular_m2).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_botones, text="Limpiar", command=self._limpiar_m2).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_botones, text="Exportar", command=self._exportar_m2).pack(side=tk.LEFT, padx=2)

        self.m2_aviso = ttk.Label(panel, text="", foreground="red", wraplength=260)
        self.m2_aviso.grid(row=16, column=0, columnspan=2, sticky="w")

        self.m2_resultados = tk.Text(panel, width=34, height=6, state="disabled")
        self.m2_resultados.grid(row=17, column=0, columnspan=2, pady=(10, 0))

        self.m2_panel = PanelGrafico(graficas, nfilas=1, ncolumnas=3, figsize=(11, 4))
        self.m2_panel.frame.pack(fill=tk.BOTH, expand=True)
        self.m2_panel.axes[0].set_title("Respuesta en el tiempo")
        self.m2_panel.axes[1].set_title("M vs r")
        self.m2_panel.axes[2].set_title("TR vs r")
        self.m2_panel.redibujar()

    def _simular_m2(self):
        try:
            m = leer_float(self.m2_m, "m")
            k = leer_float(self.m2_k, "k")
            c = leer_float(self.m2_c, "c")
            x0 = leer_float(self.m2_x0, "x0")
            v0 = leer_float(self.m2_v0, "v0")
            t_sim = leer_float(self.m2_tsim, "t_sim")
            r = float(self.m2_r.get())

            sistema = SistemaVibratorio(m=m, k=k, c=c)
            sol = Solucionador(sistema)
            w = r * sistema.wn

            tipo = self.m2_tipo.get()
            F0 = None
            if tipo == "Fuerza armónica":
                F0 = leer_float(self.m2_F0, "F0")
                F_func = lambda t: sistema.fuerza_armonica(t, F0, w)
            elif tipo == "Desbalance rotatorio":
                m0 = leer_float(self.m2_m0, "m0")
                e = leer_float(self.m2_e, "e")
                F_func = lambda t: sistema.fuerza_desbalance(t, m0, e, w)
                # La solución analítica cerrada que se muestra es la de
                # fuerza armónica; para desbalance/base se compara solo
                # contra la numérica, para no inducir error de signo
                # (seno vs. coseno) en la curva "analítica".
            else:  # Movimiento de la base
                Y = leer_float(self.m2_Y, "Y")
                F_func = lambda t: sistema.fuerza_equivalente_base(t, Y, w)

            t = np.linspace(0, t_sim, max(int(400 * t_sim), 400))
            x_num, v_num = sol.numerica_forzada(t, x0, v0, F_func)
            if F0 is not None:
                x_an_eval = sol.analitica_forzada_armonica(t, x0, v0, F0, w)
            else:
                x_an_eval = None

            etiqueta = f"{tipo}, r={r:.2f}, ζ={sistema.zeta:.3f}"
            resultado = dict(etiqueta=etiqueta, t=t, x=x_num, v=v_num, x_an=x_an_eval,
                              r=r, M=sistema.factor_amplificacion(r))

            if not self.m2_comparar.get():
                self._historial_m2 = []
                self.m2_panel.limpiar()
            self._historial_m2.append(resultado)

            r_curva, TR_curva = sol.curva_transmisibilidad()
            _, curvas_M = sol.curva_respuesta_frecuencia(zetas=[0.05, 0.1, 0.2, 0.4, 0.7])

            self._dibujar_m2(r_curva, TR_curva, curvas_M)

            if 0.8 < r < 1.2:
                self.m2_aviso.config(text="⚠ Advertencia: el sistema está operando cerca de la resonancia (0.8 < r < 1.2).")
            else:
                self.m2_aviso.config(text="")

            self._set_texto(
                self.m2_resultados,
                f"ωn = {sistema.wn:.4f} rad/s\n"
                f"r  = {r:.3f}\n"
                f"ω  = {w:.4f} rad/s\n"
                f"M(r) = {sistema.factor_amplificacion(r):.4f}\n"
                f"TR(r) = {sistema.transmisibilidad(r):.4f}\n",
            )
        except ParametrosInvalidosError as e:
            messagebox.showerror("Parámetros inválidos", str(e))
        except Exception as e:
            messagebox.showerror("Error inesperado", str(e))

    def _dibujar_m2(self, r_curva, TR_curva, curvas_M):
        ax_t, ax_M, ax_TR = self.m2_panel.axes
        ax_t.clear(); ax_M.clear(); ax_TR.clear()

        for res in self._historial_m2:
            if res["x_an"] is not None:
                ax_t.plot(res["t"], res["x_an"], "--", alpha=0.6, label=f"analítica ({res['etiqueta']})")
            ax_t.plot(res["t"], res["x"], label=f"numérica ({res['etiqueta']})")

        for z, M in curvas_M.items():
            r_vals = np.linspace(1e-3, 3.0, len(M))
            ax_M.plot(r_vals, M, label=f"ζ={z:g}")
        ax_TR.plot(r_curva, TR_curva, color="tab:red")
        ax_TR.axhline(1.0, color="gray", linestyle=":")
        ax_TR.axvline(np.sqrt(2), color="gray", linestyle=":")

        # marcador del punto de operación actual sobre M vs r y TR vs r
        if self._historial_m2:
            ultimo = self._historial_m2[-1]
            ax_M.plot(ultimo["r"], ultimo["M"], "ko", markersize=8, label="punto actual")

        ax_t.set_xlabel("t (s)"); ax_t.set_ylabel("x (m)"); ax_t.set_title("Respuesta en el tiempo")
        ax_M.set_xlabel("r = ω/ωn"); ax_M.set_ylabel("M"); ax_M.set_title("Factor de amplificación M vs r")
        ax_TR.set_xlabel("r = ω/ωn"); ax_TR.set_ylabel("TR"); ax_TR.set_title("Transmisibilidad TR vs r")
        for ax in (ax_t, ax_M, ax_TR):
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
        self.m2_panel.redibujar()

    def _limpiar_m2(self):
        self._historial_m2 = []
        self.m2_panel.limpiar()
        self.m2_aviso.config(text="")
        self._set_texto(self.m2_resultados, "")

    def _exportar_m2(self):
        self._exportar_csv_m2()
        self._exportar_png(self.m2_panel, "modulo2")

    def _exportar_csv_m2(self):
        if not self._historial_m2:
            messagebox.showwarning("Exportar", "No hay resultados del Módulo 2 para exportar todavía.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                             initialfile="modulo2_vibracion_forzada.csv")
        if not ruta:
            return
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["simulacion", "tiempo_s", "desplazamiento_m", "velocidad_m_s"])
            for r in self._historial_m2:
                for ti, xi, vi in zip(r["t"], r["x"], r["v"]):
                    writer.writerow([r["etiqueta"], ti, xi, vi])
        messagebox.showinfo("Exportar", f"Resultados guardados en:\n{ruta}")

    # ==================================================================
    # MÓDULO 3: Sistema de 2 GDL (cuarto de vehículo)
    # ==================================================================
    def _construir_modulo3(self, master):
        panel = ttk.Frame(master, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        graficas = ttk.Frame(master, padding=10)
        graficas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(panel, text="Masa no suspendida: rueda (m1, k1, c1)", font=("", 10, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(panel, text="(m1 está unida directamente al camino por k1,c1)",
                  font=("", 8, "italic")).grid(row=1, column=0, columnspan=2, sticky="w")
        self.m3_m1 = self._campo_entry(panel, 2, "m1, masa de la rueda (kg):", "40")
        self.m3_k1 = self._campo_entry(panel, 3, "k1, rigidez neumático (N/m):", "180000")
        self.m3_c1 = self._campo_entry(panel, 4, "c1, amortig. neumático (N·s/m):", "0")

        ttk.Label(panel, text="Masa suspendida: carrocería (m2, k2, c2)", font=("", 10, "bold")).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(panel, text="(m2 cuelga de la rueda a través de k2,c2)",
                  font=("", 8, "italic")).grid(row=6, column=0, columnspan=2, sticky="w")
        self.m3_m2 = self._campo_entry(panel, 7, "m2, masa de la carrocería (kg):", "300")
        self.m3_k2 = self._campo_entry(panel, 8, "k2, resorte suspensión (N/m):", "20000")
        self.m3_c2 = self._campo_entry(panel, 9, "c2, amortiguador (N·s/m):", "1500")

        self.m3_x10 = self._campo_entry(panel, 10, "x1(0), rueda (m):", "0.02")
        self.m3_x20 = self._campo_entry(panel, 11, "x2(0), carrocería (m):", "0.0")
        self.m3_tsim = self._campo_entry(panel, 12, "t_sim (s):", "3")

        self.m3_excitar_modo = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Excitar un solo modo de vibración",
                         variable=self.m3_excitar_modo).grid(row=13, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.m3_modo = tk.StringVar(value="1")
        frame_modo = ttk.Frame(panel)
        frame_modo.grid(row=14, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(frame_modo, text="Modo 1 (en fase)", value="1", variable=self.m3_modo).pack(anchor="w")
        ttk.Radiobutton(frame_modo, text="Modo 2 (contrafase)", value="2", variable=self.m3_modo).pack(anchor="w")

        frame_botones = ttk.Frame(panel)
        frame_botones.grid(row=15, column=0, columnspan=2, pady=10, sticky="w")
        ttk.Button(frame_botones, text="Simular", command=self._simular_m3).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_botones, text="Limpiar", command=self._limpiar_m3).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_botones, text="Exportar", command=self._exportar_m3).pack(side=tk.LEFT, padx=2)

        self.m3_resultados = tk.Text(panel, width=34, height=8, state="disabled")
        self.m3_resultados.grid(row=16, column=0, columnspan=2, pady=(10, 0))

        self.m3_panel = PanelGrafico(graficas, nfilas=1, ncolumnas=2, figsize=(9, 4))
        self.m3_panel.frame.pack(fill=tk.BOTH, expand=True)
        self.m3_panel.axes[0].set_title("Respuesta en el tiempo")
        self.m3_panel.axes[1].set_title("Modos de vibración")
        self.m3_panel.redibujar()

    def _simular_m3(self):
        try:
            m1 = leer_float(self.m3_m1, "m1")
            m2 = leer_float(self.m3_m2, "m2")
            k1 = leer_float(self.m3_k1, "k1")
            k2 = leer_float(self.m3_k2, "k2")
            c1 = leer_float(self.m3_c1, "c1")
            c2 = leer_float(self.m3_c2, "c2")
            x10 = leer_float(self.m3_x10, "x1(0)")
            x20 = leer_float(self.m3_x20, "x2(0)")
            t_sim = leer_float(self.m3_tsim, "t_sim")

            sistema = SistemaVibratorio2GDL(m1=m1, m2=m2, k1=k1, k2=k2, c1=c1, c2=c2)
            sol = Solucionador(sistema)
            w1, w2, modo1, modo2 = sistema.frecuencias_naturales_y_modos()

            if self.m3_excitar_modo.get():
                modo = modo1 if self.m3_modo.get() == "1" else modo2
                escala = x10 if x10 != 0 else 0.02
                x0_vec = [escala * modo[0], escala * modo[1]]
            else:
                x0_vec = [x10, x20]

            t = np.linspace(0, t_sim, max(int(400 * t_sim), 400))
            x1, x2, v1, v2 = sol.numerica_2gdl(t, x0=x0_vec, v0=[0.0, 0.0])

            self._resultado_m3 = dict(t=t, x1=x1, x2=x2, v1=v1, v2=v2)

            ax_t, ax_modos = self.m3_panel.axes
            ax_t.clear(); ax_modos.clear()
            ax_t.plot(t, x1, label="x1 (rueda)")
            ax_t.plot(t, x2, label="x2 (carrocería)")
            ax_t.set_xlabel("t (s)"); ax_t.set_ylabel("x (m)")
            ax_t.set_title("Respuesta en el tiempo"); ax_t.legend(fontsize=8); ax_t.grid(True, alpha=0.3)

            etiquetas = ["x1 (rueda)", "x2 (carrocería)"]
            ancho = 0.35
            pos = np.arange(2)
            ax_modos.bar(pos - ancho / 2, modo1 / np.max(np.abs(modo1)), ancho, label=f"Modo 1 ({w1/2/np.pi:.2f} Hz)")
            ax_modos.bar(pos + ancho / 2, modo2 / np.max(np.abs(modo2)), ancho, label=f"Modo 2 ({w2/2/np.pi:.2f} Hz)")
            ax_modos.set_xticks(pos); ax_modos.set_xticklabels(etiquetas)
            ax_modos.set_title("Modos de vibración (normalizados)")
            ax_modos.legend(fontsize=8); ax_modos.grid(True, alpha=0.3)
            self.m3_panel.redibujar()

            self._set_texto(
                self.m3_resultados,
                f"ω1 = {w1:.4f} rad/s ({w1/2/np.pi:.3f} Hz)\n"
                f"ω2 = {w2:.4f} rad/s ({w2/2/np.pi:.3f} Hz)\n"
                f"Modo 1: [{modo1[0]:.3f}, {modo1[1]:.3f}] (en fase)\n"
                f"Modo 2: [{modo2[0]:.3f}, {modo2[1]:.3f}] (contrafase)\n",
            )
        except ParametrosInvalidosError as e:
            messagebox.showerror("Parámetros inválidos", str(e))
        except Exception as e:
            messagebox.showerror("Error inesperado", str(e))

    def _limpiar_m3(self):
        self._resultado_m3 = None
        self.m3_panel.limpiar()
        self._set_texto(self.m3_resultados, "")

    def _exportar_m3(self):
        self._exportar_csv_m3()
        self._exportar_png(self.m3_panel, "modulo3")

    def _exportar_csv_m3(self):
        if self._resultado_m3 is None:
            messagebox.showwarning("Exportar", "No hay resultados del Módulo 3 para exportar todavía.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                             initialfile="modulo3_dos_gdl.csv")
        if not ruta:
            return
        r = self._resultado_m3
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["tiempo_s", "x1_m", "x2_m", "v1_m_s", "v2_m_s"])
            for ti, x1i, x2i, v1i, v2i in zip(r["t"], r["x1"], r["x2"], r["v1"], r["v2"]):
                writer.writerow([ti, x1i, x2i, v1i, v2i])
        messagebox.showinfo("Exportar", f"Resultados guardados en:\n{ruta}")

    # ------------------------------------------------------------------
    # Utilidades comunes de la ventana
    # ------------------------------------------------------------------
    @staticmethod
    def _campo_entry(master, fila, etiqueta, valor_defecto):
        ttk.Label(master, text=etiqueta).grid(row=fila, column=0, sticky="w")
        entry = ttk.Entry(master, width=14)
        entry.insert(0, valor_defecto)
        entry.grid(row=fila, column=1, sticky="w")
        return entry

    @staticmethod
    def _set_texto(widget_text, contenido):
        widget_text.config(state="normal")
        widget_text.delete("1.0", tk.END)
        widget_text.insert(tk.END, contenido)
        widget_text.config(state="disabled")

    @staticmethod
    def _exportar_png(panel_grafico, nombre_modulo):
        ruta = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")],
            initialfile=f"{nombre_modulo}_{datetime.date.today().isoformat()}.png",
        )
        if ruta:
            panel_grafico.exportar_png(ruta)
            messagebox.showinfo("Exportar", f"Gráfica guardada en:\n{ruta}")
