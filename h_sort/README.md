# h_sort — Homo-Sort v3 con perfiles por escenario

| Archivo | Qué es |
|---|---|
| `comun.py`, `homo_sort.py` | Copias **sin cambios** de Homo-Sort v3 congelado (D42), del commit `703d95a` del repo de la tesis. No se editan aquí |
| `perfiles.py` | Extiende Homo-Sort v3: interruptores nuevos (apagados por defecto) y los perfiles `dron` y `cctv` |
| `pruebas_perfiles.py` | Pruebas: sintéticas y, con `--videos`, con los videos CCTV |

## Uso

```python
from perfiles import crear_tracker

tracker = crear_tracker(fps=25, perfil="cctv", nombres_clases=detector.names)
tracks = tracker.actualizar(frame_bgr, detecciones)          # Nx6 [x1, y1, x2, y2, conf, clase] en px originales

# cualquier interruptor se puede cambiar encima del perfil
tracker = crear_tracker(25, "cctv", detector.names, c7=False, prof_r=0.8)
```

## Perfiles

| | `dron` | `cctv` |
|---|---|---|
| Base | Homo-Sort v3 (D42) tal cual | Homo-Sort v3 |
| `max_box_area_frac` | 0.03 | 0.60 |
| `use_proposals` (agnosticidad) | True | False |
| `c7` (OCR IoU ≥ 0.30, memoria 0.5 s + ORU) | False | True |
| `profundidad` (pies coherentes, r autocalibrado en 2 s) | False | True |

La evidencia de cada valor está en `../perfil_cctv.md`.

## Interruptores nuevos (`ConfigHSort`)

- **C7:** `c7`, `c7_iou`, `c7_memoria_sec`.
- **Profundidad:** `profundidad`, `prof_umbral` (cambio de escala mínimo), `prof_tol_r` (margen de Δpies/Δalto), `prof_calib_sec` / `prof_calib_min` / `prof_calib_conf` (autocalibración), `prof_borde_px`, `prof_r` (r fijo; `None` = autocalibrar).
- **Diagnóstico:** `tracker.r_info` dice qué r se usa y de dónde salió.

## Garantías (las comprueba `pruebas_perfiles.py`)

- **Perfil `dron` == Homo-Sort v3:** en secuencias sintéticas y en los 4 videos CCTV, mismas cajas, IDs, clases y marcas de movimiento.
- **C7 de `perfiles.py` == C7 estricta de `demo_personas_homo_sort_c7.ipynb`** (cctv_1 y cctv_2).
- **Profundidad de `perfiles.py` == variante `linea_2s` de `prueba_mov_perspectiva.ipynb`** (los 4 videos).

```bash
cd h_sort && python pruebas_perfiles.py --videos
```

Las pruebas con videos necesitan `../cctv_*.mp4` y las cachés `../salidas_pruebas/dets_*.pkl`, que no se suben al repo. Sin ellas, se omiten.
