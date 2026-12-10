# H-Sort

Repository of H-Sort Tracker.

Bitácora de pruebas de **Homo-Sort v3** (el tracker propio de la tesis, versión congelada D42) fuera de su caso original (video de dron, benchmark UAVDT), en **cámaras fijas tipo CCTV** con personas y vista lateral. El objetivo es decidir qué interruptores necesita un perfil "cámara fija" sin cambiar el comportamiento del perfil base (dron).

## Qué hay aquí

| Archivo | Qué es | Orden |
|---|---|---|
| `demo_personas_homo_sort.ipynb` | Primera demo con personas: Homo-Sort v3 tal cual contra `max_box_area_frac=0.60` (`caja_abierta`) | 1 |
| `demo_personas_homo_sort_c7.ipynb` | Lo mismo + C7 de OC-SORT (OCR + ORU) y C7 estricta (OCR con IoU ≥ 0.30 y memoria de 0.5 s) | 2 |
| `demo_personas_homo_sort_c7_yolo11s.ipynb` | Lo mismo con el detector `yolo11s` (¿separa a las personas que caminan juntas?) | 3 |
| `pruebas_cctv.ipynb` | Pruebas de C2 (borrar duplicados), del decisor "¿se mueve?" y de la agnosticidad (propuestas sin clase) | 4 |
| `resumen_pruebas_cctv.md` | Resultados y propuesta de interruptores de `pruebas_cctv.ipynb` | 4 |

Los notebooks se guardan **ejecutados**, con sus tablas de resultados.

## Qué NO está en el repo

Los videos, los videos de salida y las hojas de recortes (`.mp4`, `.jpg`) muestran a personas reales, así que no se suben (ver `.gitignore`). Tampoco las cachés de detecciones (`.pkl`) ni los pesos de los detectores. Las carpetas `salidas*/` solo traen sus CSV: coordenadas de cajas, IDs y métricas.

Para volver a ejecutar los notebooks hacen falta, en la máquina local, los videos `cctv_*.mp4` en esta carpeta y los pesos de YOLO en las rutas que indica la celda 5.1.

## Estado del perfil CCTV

Decidido hasta ahora: `max_box_area_frac` 0.60, C7 estricta encendida, C2 sin cambio, agnosticidad apagada, estabilización encendida (pendiente de confirmar) y el detector fuera del perfil. El detalle está en `resumen_pruebas_cctv.md`.
