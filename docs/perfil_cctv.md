# Perfil "cámara fija" (CCTV) de Homo-Sort v3

Fuente única de las decisiones del perfil. El perfil base (dron, UAVDT, D42) **no cambia**.

**Implementado** en `h_sort/perfiles.py` (`crear_tracker(fps, perfil="cctv")`), con pruebas en `h_sort/pruebas_perfiles.py`. Uso: ver el `README.md` de la raíz.

**De dónde sale la evidencia:** los notebooks y resúmenes citados abajo ya no están en `main` (se sacaron para dejar el repo limpio), pero siguen en el historial del repo:

| Notebook / resumen | Commit | PR |
|---|---|---|
| `demo_personas_homo_sort*.ipynb`, `pruebas_cctv.ipynb`, `resumen_pruebas_cctv.md` | `5c3244a` | #1 |
| `prueba_h_cctv.ipynb`, `resumen_prueba_h.md` | `33d5ef6` | #1 |
| `prueba_mov_perspectiva.ipynb`, `resumen_mov_perspectiva.md` | `52c0e3e` | #2 |

Por ejemplo: `git show 52c0e3e:resumen_mov_perspectiva.md`. Todo es revisión visual en 4 videos CCTV, sin anotaciones.

Última actualización: 2026-12-10.

| Interruptor | Dron (base, D42) | CCTV | Evidencia |
|---|---|---|---|
| `max_box_area_frac` | 0.03 | **0.60** | Demo de personas: con 0.03, en la plaza casi no se seguía a nadie (7 de 8 personas superan el 3 % del frame) |
| C7 estricta (OCR IoU ≥ 0.30, memoria 0.5 s; ORU) | apagada | **encendida** | `demo_personas_homo_sort_c7.ipynb`: en la calle, IDs cortos de 33 a 24 con ~2 reasociaciones equivocadas. Valores elegidos tras ver los errores de la C7 original: hay que confirmarlos con otros videos |
| C2 `dedup_iou` | 0.85 | **0.85** | `pruebas_cctv.ipynb`: no se activó en ningún video |
| Agnosticidad (`use_proposals`) | encendida | **apagada** | `pruebas_cctv.ipynb`: su seguro la apaga en el 100 % de los frames; sin él mete ruido y no recupera personas. Rediseño pendiente (MOG2 + máscara de zonas) |
| Estabilización (H) | encendida | **encendida** (a adaptar por instalación) | `prueba_h_cctv.ipynb`: no cambia IDs; protege a las personas quietas de la deriva; cuesta 8–10 ms por frame |
| Decisor "se mueve" | lateral: `max(6 px, 0.30·√área)` | lateral igual **+ profundidad con pies coherentes, r autocalibrado en línea** (`actual+pies_linea`) | `prueba_mov_perspectiva.ipynb`: en la cámara baja capta a 10 ciclistas que se acercan; en la multitud no agrega falsos positivos (1–2); 2 s de detecciones bastan para estimar r |
| Detector | — | fuera del perfil | Componente externo. En CCTV conviene uno entrenado con multitudes (CrowdHuman, pendiente) |

## Detalle del decisor con profundidad (`actual+pies_linea`)

- **Lateral:** igual que el decisor actual.
- **Profundidad:** cuenta como movimiento si, en la ventana de 1 s, se cumplen las cuatro condiciones:
  - el alto de la caja cambia más de un 10 % (|ln(alto final / alto inicial)| > 0.10) de forma sostenida (rectitud ≥ 0.60 en ln(alto));
  - la caja no toca el borde del frame;
  - el borde inferior (los pies) se mueve en el mismo sentido que el alto;
  - Δpies/Δalto ∈ [r/2, 2r].
- **Autocalibración de r:** `y_pies = y_horizonte + r·alto`, con ajuste robusto (RANSAC) sobre las detecciones de los primeros T segundos (≥ 30 detecciones con conf ≥ 0.5 y tamaños variados). r se congela al estimarse. Mientras no hay r, solo decide el criterio lateral.
- **T:** 2 s como mínimo, según la prueba. En producción conviene calibrar más tiempo al instalar la cámara y guardar r por cámara.

## Pendiente

1. ~~Implementar los perfiles como código~~ → hecho (2026-12-10), `h_sort/`.
2. Agnosticidad para cámara fija (MOG2 + máscara de zonas a ignorar).
3. Calibración del piso por el usuario (homografía imagen→piso), como mejora sobre la autocalibración.
4. Detector CrowdHuman.
5. Validación con anotaciones (MOT17 para personas; UA-DETRAC para vehículos).
