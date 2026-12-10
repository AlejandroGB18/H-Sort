# "Se mueve" con perspectiva — resumen

Fecha: 2026-12-10 · Notebook: `prueba_mov_perspectiva.ipynb` · Resultados: `salidas_mov_perspectiva/` · Revisión a ojo, sin anotaciones.

**Base:** Homo-Sort v3 + `max_box_area_frac=0.60`, agnosticidad apagada, H estimada, `yolo11n` (personas), sin C7. Solo cambia el decisor de "se mueve"; el tracking (IDs y cajas) es idéntico en las tres corridas, comprobado.

## Hallazgo previo

El umbral lateral actual, `max(6 px, 0.30·√(ancho·alto))`, **ya escala con el tamaño**: para una persona equivale a ~0.20 alturas de cuerpo por segundo. Lo de "lejos/cerca" ya estaba casi resuelto. Lo que faltaba era la **profundidad**.

## Decisores comparados

| Decisor | Movimiento si… |
|---|---|
| `actual` | desplazamiento > `max(6 px, 0.30·√área)` y rectitud ≥ 0.60 |
| `alturas` | desplazamiento > `max(6 px, 0.20·alto)` y rectitud ≥ 0.60 |
| `alturas+prof` | `alturas`, **o** el alto de la caja cambia > 10 % en 1 s de forma sostenida (rectitud ≥ 0.60 en ln(alto)), sin tocar el borde del frame |

Valores fijados antes de ver resultados.

## Resultados

| Video | Tracks | Nunca en movimiento (act / alt / prof) | Filas en movimiento (act / alt / prof) | Tracks que cambian vs `actual` |
|---|---|---|---|---|
| cctv_1 (plaza) | 17 | 5 / 5 / 5 | 60 % / 57 % / 57 % | 1 |
| cctv_2 (calle, lateral) | 55 | 41 / 40 / 39 | 26 % / 26 % / 26 % | 2 |
| cctv_3 (bicicletas hacia la cámara) | 42 | 12 / 12 / 9 | 47 % / 48 % / **62 %** | 10 |
| cctv_4 (plaza llena, elevada) | 93 | 57 / 62 / **32** | 11 % / 10 % / **24 %** | 43 |

### `alturas` (solo cambia el umbral lateral)
Prácticamente igual que `actual`: cambia en 1–5 tracks por video, en ambas direcciones (por ejemplo, el guardia de pie de `cctv_2` baja de 17 % a 7 %, y un peatón de `cctv_1` baja de 90 % a 69 %). **No hay razón para cambiar el umbral lateral.**

### `alturas+prof` (agrega la profundidad)
- **cctv_3 (escena limpia, objetos que se acercan): funciona muy bien.** Los 10 tracks que cambian son ciclistas y motociclistas que vienen hacia la cámara. Ahora se marcan en movimiento, y antes (más pronto que el decisor actual). No vi ningún error.
- **cctv_4 (multitud): falla.** De los 43 tracks que cambian, la mayoría son **personas de pie** que levantan los brazos para tomar fotos, miran hacia arriba, se agachan o quedan parcialmente tapadas por las cabezas de delante. Todo eso cambia el alto de la caja sin que la persona se desplace: ~25 falsos positivos claros contra ~8 peatones bien captados.
- **cctv_1 y cctv_2:** casi sin efecto (0–1 tracks).

## Conclusión

El cambio de escala **sí detecta el movimiento en profundidad** cuando la caja refleja el cuerpo completo y estable (vehículos, ciclistas, escenas despejadas). **No es confiable con personas en multitud**, porque el alto de la caja cambia por la postura y las oclusiones. Tal como está, no conviene activarlo por defecto.

## Opciones que se plantearon

1. **Exigir coherencia de los pies** ← elegida, ver abajo.
2. Subir el umbral (por ejemplo, 20 %): descartada, porque sería ajustar con estos mismos videos.
3. Ir directo a la calibración del piso (opción b): sigue siendo la meta.

---

## Segunda ronda: coherencia de los pies (2026-12-10)

**Geometría:** con una cámara por encima del piso, una persona a distancia Z tiene caja de alto `h ∝ 1/Z`, y sus pies quedan bajo el horizonte a `∝ altura_cámara/Z`. Al acercarse, la caja crece y los pies bajan **en proporción**: `Δpies ≈ r·Δalto`, con `r ≈ altura_cámara / altura_persona`. Levantar los brazos, mirar hacia arriba o agacharse cambia el alto sin mover los pies.

### Intento 1 · `actual+pies` (mínimo fijo)
La profundidad cuenta si los pies se mueven en el mismo sentido que el alto y al menos 0.25·|Δalto| (valor fijado antes, para cámaras a ≥ 0.4 m). El lateral queda como el actual.

**Casi no ayudó:** en `cctv_4` solo corrigió 3–4 de los ~25 falsos positivos.

### Por qué falló: cada cámara tiene su propio r
Ajuste robusto `y_pies = y_horizonte + r·alto` con las detecciones de cada video (sin GT):

| Video | Ajuste | Inliers | Cámara |
|---|---|---|---|
| cctv_3 | y_pies ≈ 1103 + 0.74·alto | 95 % | baja, horizonte a mitad de imagen |
| cctv_2 | ≈ 1328 + 0.79·alto | 74 % | a la altura de los ojos |
| cctv_1 | ≈ −184 + 1.22·alto | 80 % | algo elevada |
| cctv_4 | ≈ −577 + 3.08·alto | 60 % | elevada, mirando hacia abajo |

En la cámara elevada, acercarse mueve los pies ~3 veces el cambio de alto. El mínimo de 0.25 lo cumple cualquier vaivén del borde inferior.

### Intento 2 · `actual+pies_cal` (r autocalibrado por cámara)
La profundidad cuenta si `Δpies/Δalto ∈ [r/2, 2r]`. El margen ×2 se fijó antes de correrlo.

| Video | Tracks que cambian vs `actual` | Revisión |
|---|---|---|
| cctv_1 | 0 | — |
| cctv_2 | 1 (ID 102) | — |
| **cctv_3** | **10** | Los mismos 10 ciclistas y motociclistas que se acercan, igual que con `alturas+prof` (uno con algo menos de marca) |
| **cctv_4** | **3** (contra 42 de `alturas+prof`) | IDs 115 y 128 suben un poco; ID 163 (hombre de pie tomando fotos) sigue siendo falso positivo |

**En resumen:** los falsos positivos de la multitud bajan de ~25 a 1–2, y se conservan los 10 aciertos de las bicicletas.

Una observación: en la cámara elevada casi ya no actúa la profundidad. Eso tiene sentido, porque desde arriba acercarse **mueve los pies hacia abajo en la imagen**, y eso ya lo capta el criterio lateral. La profundidad aporta donde hace falta: en cámaras bajas, donde acercarse casi no desplaza la caja.

### Lo que falta para usarlo
- **Autocalibración en línea:** aquí r se estimó con todas las detecciones del video. En una cámara real se estimaría con los primeros segundos (o minutos) de uso y se congelaría. No está implementado ni probado.
- **Supuestos:** piso plano y personas de alto parecido. El ajuste de `cctv_4` tiene solo 60 % de inliers (niños, oclusiones), y aun así funcionó.
- **Es la versión "sin calibración del usuario" de la opción (b):** la recta `y_pies = y_horizonte + r·alto` ya es una calibración parcial del piso, sacada de las propias detecciones.

**Propuesta para el perfil CCTV:** `actual+pies_cal`, con r autocalibrado en los primeros segundos. Queda pendiente probar esa versión en línea.

---

## Tercera ronda: autocalibración en línea (2026-12-10)

`linea_Ts`: durante los primeros T segundos el tracker junta detecciones y la profundidad queda apagada (decide como `actual`). Al cumplir T estima r **una sola vez** y lo congela; si aún no hay ≥ 30 detecciones útiles, sigue juntando. T = 2 s y 4 s, fijados antes de correr.

### ¿r es estable en el tiempo?

| Video | r con todo el video | r por tramos de 2 s | r en línea a los 2 s | r en línea a los 4 s |
|---|---|---|---|---|
| cctv_1 | 1.22 | 1.53 · 1.25 · 1.20 · 1.08 · 0.97 | 1.53 | 1.38 |
| cctv_2 | 0.79 | 0.93 · 0.82 · 0.81 | 0.93 | 0.84 |
| cctv_3 | 0.74 | 0.78 · 0.82 · 0.72 · 0.67 · 0.76 | 0.78 | 0.80 |
| cctv_4 | 3.08 | 2.98 · 3.05 · 3.03 · 3.20 · 2.77 | 2.98 | 3.01 |

Con 2 s, r queda a menos de ±25 % del valor del video completo. En las cámaras baja y elevada (`cctv_3`, `cctv_4`) queda a menos de ±10 %. `cctv_1` es la que más varía: es la cámara con más deriva (prueba de la H) y con pocas personas al inicio.

### ¿Cambia el "se mueve"?

Comparado con r calibrado con todo el video, **solo en los frames después de congelar r**:

| Video | Tracks después de congelar (2 s / 4 s) | Tracks que difieren (2 s / 4 s) |
|---|---|---|
| cctv_1 | 14 / 12 | 0 / 0 |
| cctv_2 | 46 / 36 | 0 / 0 |
| cctv_3 | 34 / 24 | 1 / 1 |
| cctv_4 | 85 / 78 | 0 / 0 |

**Una vez congelado, r en línea decide prácticamente igual que r calibrado con todo el video.** El margen [r/2, 2r] absorbe la diferencia de estimación.

**El costo:** durante los primeros T segundos no hay profundidad. En `cctv_3`, las filas marcadas por profundidad bajan de 9.4 % (r de todo el video) a 7.2 % (T = 2 s) y 5.6 % (T = 4 s). Pasa porque estos videos duran 7–12 s y la calibración se come una parte grande. En una cámara real, la calibración se haría una vez, al instalarla, y se guardaría.

### Conclusión

La autocalibración en línea funciona: **2 s de detecciones bastan** para estimar r lo suficientemente bien en estos 4 videos. Propuesta para el perfil CCTV: `actual+pies_linea`, que calibra r con los primeros segundos (2 s como mínimo; en producción, mejor más tiempo, y guardarlo por cámara) y luego aplica la profundidad con pies coherentes.

**No comprobado:** escenas donde al inicio no haya gente o solo personas de un mismo tamaño (r no se puede estimar y el decisor se queda como `actual`); pisos con desnivel o escaleras; recalibrar si la cámara se mueve.
