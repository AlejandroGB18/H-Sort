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

Última actualización: 2026-12-11.

| Interruptor | Dron (base, D42) | CCTV | Evidencia |
|---|---|---|---|
| `max_box_area_frac` | 0.03 | **0.60** | Demo de personas: con 0.03, en la plaza casi no se seguía a nadie (7 de 8 personas superan el 3 % del frame) |
| C7 estricta (OCR IoU ≥ 0.30, memoria 0.5 s; ORU) | apagada | **encendida** | `demo_personas_homo_sort_c7.ipynb`: en la calle, IDs cortos de 33 a 24 con ~2 reasociaciones equivocadas. Valores elegidos tras ver los errores de la C7 original: hay que confirmarlos con otros videos |
| C2 `dedup_iou` | 0.85 | **0.85** | `pruebas_cctv.ipynb`: no se activó en ningún video |
| Agnosticidad (`use_proposals`) | encendida | **apagada** (decisión final, 2026-12-11) | `pruebas_cctv.ipynb`: la de dron no sirve (su seguro la apaga en el 100 % de los frames; sin él, ruido). Rediseño con modelo de fondo: tampoco recupera objetos desconocidos (ver abajo). Para objetos sin clase, ampliar las clases del detector |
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

## Agnosticidad en cámara fija: por qué queda apagada

Se probó reemplazar la resta de dos frames del dron por un **modelo de fondo**, en tres versiones: MOG2; MOG2 estabilizado con la H; y un fondo "ideal" (mediana de todo el clip, optimista porque usa frames futuros). Experimento local, no está en el repo.

**Medida:** una propuesta cuenta si se solapa al menos un 30 % (IoU ≥ 0.3) con el objeto. Se probó con personas escondidas al detector (10 en 4 videos) y con los vehículos de `cctv_3` (~3 000 cajas de YOLO con todas sus clases, desconocidas para un detector de personas).

| | MOG2 | MOG2 + H | Fondo ideal |
|---|---|---|---|
| Personas escondidas recuperadas | 0–30 % | 0–43 % | 0–56 % |
| Vehículos recuperados (`cctv_3`) | 0 % | 1 % | 0 % |
| Falsos positivos por frame | 0.02–2.4 | 0.04–1.4 | 0.14–6.1 |

**Por qué no funciona** (revisión visual de las máscaras de primer plano):
1. MOG2 no aprende el fondo en clips de 7–12 s: absorbe como fondo a quien se queda en los mismos píxeles (por ejemplo, ciclistas que vienen de frente).
2. Aun con un fondo bien aprendido:
   - los objetos desconocidos van **pegados** a los conocidos (la bici al ciclista, la bolsa a la persona): su mancha se funde con la de la persona detectada y se descarta;
   - en escenas llenas, las manchas se fusionan en bloques que no son ningún objeto;
   - letreros, vitrinas y pantallas generan falsos positivos.
3. El supuesto de la agnosticidad del dron, **un objeto aislado que se mueve sobre suelo despejado**, casi no se cumple en estas escenas.

**Decisión:** apagada en CCTV y conservada en el dron. Para objetos que un detector de personas no conoce, en CCTV conviene **ampliar las clases del detector** (YOLO con COCO ya reconoce bicicletas, motos, coches, maletas…) o usar uno de vocabulario abierto, como YOLO-World.

**Ideas no probadas que podrían cambiarlo:**
- videos largos de una cámara realmente fija, en escenas menos llenas;
- un **polígono de suelo** marcado por el instalador (una mancha solo cuenta si se apoya en el piso) más el tamaño esperado según la calibración, para quitar pantallas y letreros y partir manchas fusionadas;
- segmentación por instancias, para separar a la bici del ciclista.

## Pendiente

1. ~~Implementar los perfiles como código~~ → hecho (2026-12-10), `h_sort/`.
2. ~~Agnosticidad para cámara fija~~ → probada con modelo de fondo, no viable; queda apagada (2026-12-11). Se retomaría solo con videos largos o con el polígono de suelo.
3. Calibración del piso por el usuario (homografía imagen→piso), como mejora sobre la autocalibración.
4. Detector CrowdHuman.
5. Validación con anotaciones (MOT17 para personas; UA-DETRAC para vehículos).
