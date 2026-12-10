"""H-Sort: Homo-Sort v3 con perfiles por escenario (`dron`, `cctv`).

    from h_sort import crear_tracker
    tracker = crear_tracker(fps=25, perfil="cctv", nombres_clases=detector.names)

`comun.py` y `homo_sort.py` son copias exactas del tracker de la tesis e importan entre sí con `from comun import ...`;
por eso esta carpeta se agrega al path antes de importarlos.
"""
import os
import sys

_AQUI = os.path.dirname(os.path.abspath(__file__))
if _AQUI not in sys.path:
    sys.path.insert(0, _AQUI)

from perfiles import (PERFILES, ConfigHSort, DecisorProfundidad, TrackerHSort, config_perfil,  # noqa: E402
                      crear_tracker, estimar_r)

__all__ = ["PERFILES", "ConfigHSort", "DecisorProfundidad", "TrackerHSort", "config_perfil", "crear_tracker", "estimar_r"]
