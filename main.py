"""
main.py
=======

Punto de entrada del Simulador de Vibraciones Mecánicas.

Ejecutar con:
    python main.py

Requiere Python 3.9+ y las librerías listadas en requirements.txt
(numpy, scipy, matplotlib). Tkinter viene incluido con Python en
Windows/macOS; en Linux puede requerir instalar el paquete del sistema
"python3-tk" (por ejemplo: sudo apt install python3-tk).
"""

from interfaz import VentanaPrincipal


def main():
    app = VentanaPrincipal()
    app.mainloop()


if __name__ == "__main__":
    main()
