# Simulador de Vibraciones Mecánicas con Interfaz Gráfica en Python

Trabajo investigativo — Programación para Ingenieros, Departamento de
Ingeniería Mecánica, Universidad de Córdoba.

## Descripción

Aplicación de escritorio con interfaz gráfica (Tkinter) que simula:

1. **Módulo 1 — Vibración libre (1 GDL):** respuesta `x(t)`, diagrama
   de fase, energía, comparación numérica vs. analítica y RMSE.
2. **Módulo 2 — Vibración forzada (1 GDL):** fuerza armónica,
   desbalance rotatorio o movimiento de la base; curvas `M` vs `r` y
   `TR` vs `r`; aviso de resonancia.
3. **Módulo 3 — Sistema de 2 GDL (cuarto de vehículo):** frecuencias
   naturales, modos de vibración y respuesta en el tiempo de la rueda
   y la carrocería.

## Estructura del código

```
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
```

## Convención de masas en el modelo de 2 GDL

En `SistemaVibratorio2GDL`, la masa 1 (`m1, k1, c1`) está unida
directamente al soporte fijo (el camino), y la masa 2 (`m2, k2, c2`)
cuelga de la masa 1. Aplicado al cuarto de vehículo:

- `m1, k1, c1` → **rueda** + neumático (toca el camino).
- `m2, k2, c2` → **carrocería** + resorte/amortiguador de la
  suspensión (cuelga de la rueda).

## Requisitos

- Python 3.10 o superior (descargar de https://www.python.org; en
  Windows, marcar la casilla **Add Python to PATH** al instalar).
- Tkinter viene incluido con Python en Windows y macOS.

## Cómo descargar el proyecto

Opción 1, sin Git: en esta página, botón verde **Code** →
**Download ZIP**, y descomprimir la carpeta.

Opción 2, con Git:

```bash
git clone https://github.com/USUARIO/simulador-vibraciones-mecanicas.git
cd simulador-vibraciones-mecanicas
```

## Instalación (solo la primera vez)

Abrir una terminal **dentro de la carpeta del proyecto** (en Windows:
abrir la carpeta, escribir `cmd` en la barra de direcciones y pulsar
Enter) y ejecutar:

```bash
pip install -r requirements.txt
```

Opcional, para instalar las librerías en un entorno aislado:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate        # Linux o macOS
pip install -r requirements.txt
```

En Linux, si falta Tkinter:

```bash
sudo apt install python3-tk
```

## Cómo abrir el simulador

Desde la misma terminal, dentro de la carpeta del proyecto:

```bash
python main.py
```

Se abre una ventana con tres pestañas (un módulo en cada una). Cada
pestaña trae valores por defecto: basta con pulsar **Simular** para
ver un resultado. Si un dato es inválido, aparece un mensaje y la
ventana sigue funcionando.

## Caso de estudio: suspensión del Honda Civic sedán 2017

Para correr el caso de estudio sin abrir la ventana:

```bash
python caso_estudio.py
```

Esto imprime los resultados en consola y guarda
`caso_estudio_suspension.png` con las gráficas. Usa el cuarto de
vehículo delantero del Honda Civic sedán 2017 (m_s = 317.5 kg,
m_u = 35.5 kg, k_s = 27 000 N/m, c_s = 2570 N·s/m, k_t = 268 000 N/m;
Fisha et al., 2026, PLOS ONE, doi:10.1371/journal.pone.0361999).

## Validación

Las clases `SistemaVibratorio` y `Solucionador` se probaron de forma
independiente (sin la interfaz): la solución numérica (`solve_ivp` y
el RK4 propio) coincide con la solución analítica con un RMSE del
orden de 1e-9 a 1e-10, y la energía total se mantiene constante en
ausencia de amortiguamiento y fuerza externa, lo que confirma que la
física del modelo está bien implementada.

## Integrantes

- José Vásquez
- Santiago Bertel
- Johnyer Peñate

Docente: Jesús David Rhenals Julio.

## Declaración sobre el uso de herramientas de inteligencia artificial

Se usó el asistente Claude (Anthropic) para generar el código de las
clases y del script del caso de estudio a partir de las
especificaciones del enunciado, redactar un borrador del informe y del
manual de usuario, y corregir errores detectados durante la revisión.
El grupo ejecutó el simulador, tomó las capturas y revisó los
resultados, como se declara en el informe.
