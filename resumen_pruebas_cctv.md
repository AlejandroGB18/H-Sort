# Pruebas de Homo-Sort v3 en CCTV — resumen

Fecha: 2026-12-10 · Notebook: `pruebas_cctv.ipynb` · Resultados: `salidas_pruebas/` · Fuera del repo.

**Base de todas las pruebas:** `caja_abierta` = Homo-Sort v3 (D42) + `max_box_area_frac=0.60`, detector `yolo11n` (personas, conf 0.25), sin C7.
Videos: `cctv_1` (plaza, 25 fps, 256 frames) y `cctv_2` (calle con vista lateral, 60 fps, 438 frames).
**Sin anotaciones:** todo lo que dice "correcto" o "error" es revisión a ojo de recortes.

Control previo: la versión instrumentada del tracker (`TrackerPrueba`) da las mismas cajas e IDs que el demo `caja_abierta` en los dos videos.

---

## Prueba 1 · C2 (borrar duplicados)

| Video | Borrados con C2 encendida | IDs con C2 encendida / apagada |
|---|---|---|
| cctv_1 | **0** | 17 / 17 (salida idéntica) |
| cctv_2 | **0** | 55 / 55 (salida idéntica) |

**Resultado:** en estos videos C2 **nunca se activa**. Para borrar, exige un track activo y uno perdido con IoU > 0.85 (sin inflar las cajas). Eso no ocurrió ni en los cruces de la calle. El riesgo teórico (borrar a una persona tapada) no apareció, pero tampoco hubo duplicados que C2 corrigiera.

**Para decidir (regla c):** en CCTV, C2 es neutral en estos dos videos. Dejarla encendida no cuesta nada aquí. No hay evidencia ni para apagarla ni para cambiar su valor.

---

## Prueba 2 · ¿Se mueve?

Definición acordada: "se mueve" = se desplaza caminando. Se revisaron todos los tracks: 17 en la plaza y 55 en la calle (`mov_cctv_*.jpg`, `mov_tracks_*.csv`).

**Lo que funciona bien:**
- **Personas sentadas o de pie:** en la calle, unas 30 personas sentadas en la escalera quedan "quietas" el 100 % del tiempo. Ninguna se marca en movimiento por gesticular, usar el celular o balancearse.
- **Peatones que cruzan de lado:** se marcan en movimiento. Plaza: IDs 1, 3, 10, 13, 17, 34, 59. Calle: IDs 3, 14, 32, 37, 71, 98, 111.

**Errores encontrados, agrupados por tipo:**

| Tipo | Tracks | ¿≥ 3 (regla)? | Causa probable |
|---|---|---|---|
| Peatón con track corto (< ~0.5 s) nunca marcado | calle 41, 135, 81, 57 | **Sí** | El decisor necesita al menos media ventana de historia (30 frames a 60 fps). Si el ID se fragmenta, el track muere antes de decidir. Viene de la fragmentación, no de un umbral |
| Arranque: todo peatón empieza "quieto" ~1 s | todos los peatones | (es diseño) | Ventana de 1 s + 3 evaluaciones de histéresis. Igual que en el dron |
| Persona quieta que parpadea "en movimiento" | plaza 7; calle 63 (claros); calle 13 (dudoso) | Límite (2 claros + 1 dudoso) | La caja salta (gestos, oclusión parcial, cambio de ID) y el centro se desplaza |
| Camina alejándose de o hacia la cámara, marcado quieto | calle 84 (claro); calle 26 (dudoso) | No | Se mueve en profundidad: la caja casi no se desplaza en la imagen |
| Cambio de ID que arrastra la marca | plaza 2; calle 77, 90, 131 | — | Problema del tracker (fragmentación y cambios de ID), no del decisor |

**Para decidir (regla: patrón en ≥ 3 tracks):** el único patrón que cumple la regla es el de los tracks cortos. Su causa no es un valor del decisor sino la fragmentación (C7 y ReID atacan eso). Un interruptor posible sería acortar `window_sec` en CCTV, pero no lo probé. El caso "camina hacia la cámara" existe pero aparece una sola vez clara.

---

## Prueba 3 · Agnosticidad (propuestas sin clase)

**Objetos reales no-persona:** yolo11n con todas las clases, 1 de cada 5 frames (`objetos_no_persona.csv`). Solo aparecen cosas que lleva una persona: bolsos, celulares, mochilas, maletas, alguna patineta. No hay ningún objeto independiente en movimiento que probar.

**Personas escondidas al detector:** plaza, IDs 34 y 3 (peatones). Calle, IDs 3, 37 y 14 (peatones) y 24 (sentado, control). Verificado a ojo en `escondidos_cctv_*.jpg`. El ID 3 de la calle termina pegado a otra persona (cambio de ID de la corrida base).

### 3a · Las 4 variantes acordadas: no se generan propuestas

En **todas** (nativa, H = identidad, `max_area` 0.60 y ambas), entran **~0 propuestas por frame** y ningún escondido queda cubierto por una propuesta.

**Causa:** el seguro `max_residual = 3.5` descarta todas las propuestas del frame si la diferencia media entre los dos frames alineados supera 3.5 niveles de gris. Su objetivo es detectar una homografía fallida. En CCTV salta en el **100 %** de los frames:

| Video | Diferencia media, H estimada | Diferencia media, H = identidad | Umbral |
|---|---|---|---|
| cctv_1 | 16.5 | 17.3 | 3.5 |
| cctv_2 | 7.2 | 6.8 | 3.5 |

No es mala alineación: las personas grandes cambian mucha imagen al moverse. Desde el dron, con objetos pequeños, eso no pasa.

### 3b · Diagnóstico extra (fuera del plan): las mismas 4 variantes sin el seguro

| Video | Variante | Propuestas por frame (sin esconder) | IDs de propuestas emitidos (sin esconder) |
|---|---|---|---|
| cctv_1 | nativa | 0.4 | 7 |
| cctv_1 | H = identidad (+ área) | 0.55 | 7 |
| cctv_2 | nativa (+ área) | 14.5 | **255** |
| cctv_2 | H = identidad (+ área) | 19.9 | **386** |

- **Calle:** se llena de falsos positivos. Los recortes (`fp_sinseguro_*.jpg`) muestran manchas pequeñas en **pantallas y letreros luminosos**, reflejos en vitrinas, bordes y piso: cambios de brillo de cosas fijas.
- **Los escondidos no se recuperan como personas.** Con el criterio automático (centro de una propuesta dentro de la caja), el ID 37 sale "cubierto" el 85 %. Pero los recortes (`agn_sinseguro_*.jpg`) muestran que son **fragmentos pequeños sobre su camisa**, no una caja de persona. Los IDs 14 y 3 casi no reciben propuestas. El control sentado queda "cubierto" por la pierna de alguien que pasa delante. **El criterio automático sobreestima la cobertura.**
- **H = identidad da más ruido que la H estimada** (19.9 contra 14.5 propuestas por frame en la calle). La cámara no está perfectamente quieta, o hay vibración o compresión que la H compensa.

**Para decidir (regla: recuperar ≥ 2 de 3 peatones sin llenar la escena):** **no se cumple** en ninguna variante, ni con ni sin el seguro. Así como está diseñada (resta de frames, manchas pequeñas, pensada para objetos chicos vistos desde arriba), la agnosticidad **no sirve en CCTV**. Con el seguro no hace nada; sin el seguro produce ruido y fragmentos.

---

## Propuesta de interruptores para el perfil CCTV (para discutir)

| Interruptor | Dron (base) | CCTV propuesto | Por qué |
|---|---|---|---|
| `max_box_area_frac` | 0.03 | 0.60 | Imprescindible (demo anterior) |
| C2 `dedup_iou` | 0.85 | 0.85 (sin cambio) | Neutral: no se activó |
| `use_proposals` (agnosticidad) | encendida | **apagada** | No recupera objetos y, sin su seguro, mete ruido. En el dron se conserva |
| Decisor de movimiento | actual | actual (sin cambio por ahora) | Personas quietas y peatones laterales bien; el patrón de tracks cortos viene de la fragmentación |
| Estabilización | encendida | **encendida** (no H = identidad) | H = identidad no ahorró ruido; la H estimada compensa vibración |
| C7 estricta (OCR IoU ≥ 0.30, memoria 0.5 s) | apagada | **encendida** | Del demo anterior: en la calle bajó los IDs cortos de 33 a 24 con ~2 reasociaciones equivocadas |

### Decisiones de la revisión (2026-12-10)

- **Aceptado:** `max_box_area_frac` 0.60; C7 estricta encendida solo en CCTV (sus valores se eligieron viendo los errores de la C7 original: hay que confirmarlos con otros videos); C2 sin cambio; agnosticidad apagada; el detector queda fuera del perfil.
- **Estabilización:** encendida mientras tanto. Falta comparar H estimada contra H = identidad **con la agnosticidad apagada**: IDs y cambios de ID, "se mueve" en personas quietas y tiempo por frame.
- **"Se mueve" con perspectiva:** probar primero el desplazamiento en alturas de cuerpo más el cambio de escala (movimiento en profundidad). La meta es combinarlo después con una calibración del piso (homografía imagen→piso).
- **Agnosticidad para cámara fija:** rediseño con un modelo de fondo de largo plazo (MOG2) y una máscara de zonas a ignorar.
- **Videos nuevos** (`cctv_3`, `cctv_4`) para validar.

**No comprobado:** un `window_sec` más corto para CCTV; una agnosticidad rediseñada para objetos grandes (resta de fondo de largo plazo y agrupación de manchas); cualquier medición con anotaciones.
