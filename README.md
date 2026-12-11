# H-Sort

Repository of H-Sort Tracker.

**H-Sort** es Homo-Sort v3, el tracker multiobjeto propio de la tesis (versión congelada D42), con **perfiles por escenario**:

| Perfil | Para | Equipo |
|---|---|---|
| `dron` | Video de dron (vista cenital u oblicua, cámara en movimiento). Es Homo-Sort v3 tal cual, el del benchmark UAVDT | tesis |
| `cctv` | Cámaras fijas tipo CCTV, con personas y vista lateral o elevada | CCTV |

El tracker recibe las detecciones de **cualquier detector externo** y devuelve tracks con ID, caja, clase y si el objeto **se mueve de verdad**.

## Estructura

```text
h_sort/
├── comun.py, homo_sort.py   # Homo-Sort v3 (D42), copias exactas del repo de la tesis. No se editan aquí
├── perfiles.py              # perfiles dron/cctv e interruptores nuevos (C7, profundidad)
├── __init__.py              # from h_sort import crear_tracker
└── pruebas_perfiles.py      # pruebas
docs/
└── perfil_cctv.md           # el perfil CCTV: cada interruptor, su valor y la evidencia
requirements.txt
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```python
from h_sort import crear_tracker

tracker = crear_tracker(fps=25, perfil="cctv", nombres_clases=detector.names)   # detector.names: {id: "person", ...}

for frame in video:                                   # frame BGR original (sin redimensionar)
    dets = detector(frame)                            # Nx6: [x1, y1, x2, y2, conf, clase] en px del frame original
    for t in tracker.actualizar(frame, dets):
        t.id, t.caja, t.clase, t.nombre_clase, t.conf, t.en_movimiento, t.desplazamiento_px
```

- **Detecciones:** cajas en esquinas `[x1, y1, x2, y2]`, no `[x, y, ancho, alto]` (el tracker avisa si llegan así). Conviene pasarlas con confianza baja (≥ 0.10): el tracker usa las de 0.10–0.35 como "débiles" para no perder a quien sigue visible.
- **Salida:** solo los tracks confirmados (≥ 4 detecciones). `caja` está en px del frame original y `en_movimiento` tiene histéresis (unos 1 s para encender).
- **Un tracker por cámara.** Si cambia la resolución del stream, hay que crear uno nuevo.

### Cambiar interruptores

Cualquier parámetro se puede cambiar encima del perfil:

```python
tracker = crear_tracker(25, "cctv", nombres, c7=False)                 # sin la recuperación de OC-SORT
tracker = crear_tracker(25, "cctv", nombres, prof_r=0.8)               # r fijo de una cámara ya calibrada
tracker = crear_tracker(25, "dron", nombres, max_box_area_frac=0.10)   # perfil dron con otro filtro
```

| | `dron` | `cctv` |
|---|---|---|
| `max_box_area_frac` (descartar cajas mayores a esta fracción del frame) | 0.03 | 0.60 |
| `use_proposals` (agnosticidad: objetos en movimiento sin clase) | True | False |
| `c7` (OCR con IoU ≥ 0.30 y memoria de 0.5 s + ORU, de OC-SORT) | False | True |
| `profundidad` ("se mueve" hacia o desde la cámara, con pies coherentes) | False | True |
| Estabilización con homografía | encendida | encendida |

El porqué de cada valor está en [`docs/perfil_cctv.md`](docs/perfil_cctv.md).

### Calibración de la cámara (perfil `cctv`)

Para detectar a quien camina hacia o desde la cámara, el tracker necesita el factor `r` de la cámara: `y_pies = y_horizonte + r·alto` (r ≈ altura de la cámara / altura de una persona). Por defecto lo **autocalibra** con las detecciones de los primeros 2 s y lo congela; mientras tanto, solo usa el movimiento lateral.

```python
tracker.r_info    # {'r': 0.78, 'horizonte': 1103.0, 'inliers': 0.95, 'n': 220, 'frame': 49, 'fuente': 'autocalibrado'}
```

**Recomendado en producción:** dejar que una cámara calibre con gente pasando (un par de minutos con `prof_calib_sec`), guardar `r` y pasarlo después como `prof_r`. Supone un piso plano.

## Pruebas

```bash
python h_sort/pruebas_perfiles.py
```

Las pruebas sintéticas comprueban:
- el selftest de Homo-Sort v3;
- que el perfil `dron` da exactamente lo mismo que Homo-Sort v3;
- C7, la profundidad y la autocalibración.

Con `--videos`, además, se repiten con los videos CCTV y los resultados de las pruebas originales. Esos datos no están en el repo: están en `_local/` o en la carpeta que indique `HSORT_DATOS`. Sin ellos, esas pruebas se omiten.

## Limitaciones conocidas

- **El perfil CCTV no está validado con anotaciones:** sus valores salen de una revisión visual en 4 videos (ver `docs/perfil_cctv.md`).
- **Es solo tracker:** la calidad depende mucho del detector. Con YOLO entrenado en COCO, las personas que caminan muy juntas pueden salir como una sola caja; un detector entrenado con multitudes (CrowdHuman) debería ayudar, pero no está probado.
- **Sin apariencia (ReID):** en cruces y oclusiones largas puede cambiar el ID.
- **La agnosticidad (objetos en movimiento sin clase) está apagada en CCTV:** ni la versión del dron ni un modelo de fondo recuperan objetos desconocidos en escenas CCTV (ver `docs/perfil_cctv.md`). Si necesitas seguir objetos que no son personas (bicicletas, coches, maletas…), **amplía las clases de tu detector**: el tracker sigue cualquier clase que reciba.

## Origen

`h_sort/comun.py` y `h_sort/homo_sort.py` son copias exactas del commit `703d95a` del repo de la tesis. Las pruebas que llevaron al perfil CCTV (notebooks y resúmenes) se sacaron de `main`, pero siguen en el historial del repo (PR #1 y #2, ver `docs/perfil_cctv.md`). Los videos y las imágenes de personas nunca se suben.
