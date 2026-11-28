# Simulador de Vibraciones Mecánicas con Interfaz Gráfica en Python

Trabajo investigativo — Programación para Ingenieros, Departamento de
Ingeniería Mecánica, Universidad de Córdoba.

## Descripción

Aplicación de escritorio con interfaz gráfica (Tkinter) que simula:

1. *Módulo 1 — Vibración libre (1 GDL):* respuesta x(t), diagrama
   de fase, energía, comparación numérica vs. analítica y RMSE.
2. *Módulo 2 — Vibración forzada (1 GDL):* fuerza armónica,
   desbalance rotatorio o movimiento de la base; curvas M vs r y
   TR vs r; aviso de resonancia.
3. *Módulo 3 — Sistema de 2 GDL (cuarto de vehículo):* frecuencias
   naturales, modos de vibración y respuesta en el tiempo de la rueda
   y la carrocería.

## Estructura del código


modelo.py         Clases SistemaVibratorio y SistemaVibratorio2GDL
                  (modelo físico puro, sin GUI; se puede usar desde
                  la consola o un script).
solucionador.py   Clase Solucionador (solve_ivp, RK4 propio,
                  soluciones analíticas, eigh, RMSE).
interfaz.py       Clase VentanaPrincipal (Tkinter/ttk + Matplotlib).
main.py           Punto de entrada: python main.py
caso_estudio.py   Script de consola con el caso de estudio obligatorio
                  (suspensión de un vehículo), sin abrir la ventana.
requirements.txt  Dependencias.


## Convención de masas en el modelo de 2 GDL

En SistemaVibratorio2GDL, la masa 1 (m1, k1, c1) está unida
directamente al soporte fijo (el camino), y la masa 2 (m2, k2, c2)
cuelga de la masa 1. Aplicado al cuarto de vehículo:

- m1, k1, c1 → *rueda* + neumático (toca el camino).
- m2, k2, c2 → *carrocería* + resorte/amortiguador de la
  suspensión (cuelga de la rueda).

## Instalación

bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt


En Linux, si falta Tkinter:

bash
sudo apt install python3-tk


## Ejecución

bash
python main.py


Para correr el caso de estudio de la suspensión (sin abrir la
ventana):

bash
python caso_estudio.py


Esto imprime los resultados en consola y guarda
caso_estudio_suspension.png con las gráficas.

## Validación

Las clases SistemaVibratorio y Solucionador se probaron de forma
independiente (sin la interfaz): la solución numérica (solve_ivp y
el RK4 propio) coincide con la solución analítica con un RMSE del
orden de 1e-9 a 1e-10, y la energía total se mantiene constante en
ausencia de amortiguamiento y fuerza externa, lo que confirma que la
física del modelo está bien implementada.
