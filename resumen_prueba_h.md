# Prueba de la H en CCTV: H estimada contra H = identidad — resumen

Fecha: 2026-12-10 · Notebook: `prueba_h_cctv.ipynb` · Resultados: `salidas_prueba_h/` · Revisión a ojo, sin anotaciones.

**Base:** Homo-Sort v3 + `max_box_area_frac=0.60`, **agnosticidad apagada**, `yolo11n` (personas), sin C7. Solo cambia el estabilizador: H estimada (LK + RANSAC) contra H = identidad con `ok=True`, sin cálculo.

| Video | Escena | fps | Frames |
|---|---|---|---|
| cctv_1 | Plaza, cámara elevada en diagonal | 25 | 256 |
| cctv_2 | Calle de noche, vista lateral a la altura de los ojos | 60 | 438 |
| cctv_3 | Calle, cámara baja; bicicletas y motos que vienen hacia la cámara | 25 | 288 |
| cctv_4 | Plaza muy llena, cámara elevada, humo | 25 | 291 |

## 1 · ¿Las cámaras están quietas?

Según la H estimada, entre frames consecutivos, en px de 4K:

| Video | Traslación mediana | p95 | Máximo | Deriva acumulada (x, y) |
|---|---|---|---|---|
| cctv_1 | 1.1 | 3.3 | 29.6 | −138, +79 |
| cctv_2 | 0.4 | 1.3 | 3.9 | +85, −48 |
| cctv_3 | 1.1 | 3.9 | 9.5 | −85, −7 |
| cctv_4 | 0.7 | 2.9 | 7.7 | +143, +125 |

Rotación y escala son despreciables (p95 < 0.05° y < 0.3 %). **Ninguno de los cuatro videos es de una cámara perfectamente fija:** hay una vibración pequeña y una deriva lenta de 85 a 190 px en todo el video. Parecen grabaciones en trípode o con estabilizador. Una cámara CCTV atornillada probablemente se movería menos.

## 2 · IDs y fragmentación: prácticamente iguales

| Video | IDs (est / id) | Cortos < 1 s (est / id) | Cajas que coinciden entre corridas (IoU > 0.9) |
|---|---|---|---|
| cctv_1 | 17 / 17 | 6 / 6 | 100 % |
| cctv_2 | 55 / 55 | 33 / 32 | 97 % |
| cctv_3 | 42 / 43 | 14 / 16 | 99 % |
| cctv_4 | 93 / 93 | 20 / 19 | 100 % |

**Con la agnosticidad apagada, la H casi no cambia el seguimiento:** el emparejamiento por IoU tolera de sobra una vibración de 1 a 4 px.

## 3 · "Se mueve": aquí sí hay diferencias, en las dos direcciones

| Video | Tracks emparejados | Tracks donde cambia la marca (> 10 % de sus frames) | Más movimiento con identidad / con estimada |
|---|---|---|---|
| cctv_1 | 17 | 0 | — |
| cctv_2 | 55 | 8 | 7 / 1 |
| cctv_3 | 42 | 11 | 8 / 3 |
| cctv_4 | 93 | 13 | 12 / 1 |

Con identidad se marca más movimiento. Revisión a ojo de las divergencias (`divergencias_mov_*.jpg`):

- **cctv_2 (calle):** identidad acierta mejor con 2 tracks (la mujer que se aleja, la pareja que camina). Se equivoca con 3 personas quietas que marca en movimiento (un guardia de pie, un hombre sentado, una mujer de pie). Hay 2 casos dudosos.
- **cctv_3 (bicicletas hacia la cámara):** identidad acierta en ~8 ciclistas y motociclistas que **se acercan** y que la H estimada marcaba quietos o tarde. La estimada acierta en ~2 que identidad no marca. Hipótesis: en esta cámara baja, los vehículos que se acercan ocupan gran parte de la imagen y "arrastran" la H estimada, que absorbe parte de su movimiento. No está comprobado.
- **cctv_4 (plaza llena):** identidad acierta mejor con varios peatones de la multitud, pero marca en movimiento a gente **de pie** que gira o mira hacia arriba (2–3 casos claros). Mezclado.

**En resumen:** ninguna gana en todo. La H estimada protege a las personas quietas de la deriva de la cámara. La identidad detecta mejor el movimiento en profundidad (hacia la cámara), porque no deja que los objetos grandes contaminen la H. Esto confirma que el "se mueve" con perspectiva (desplazamiento en alturas de cuerpo + cambio de escala) es el siguiente paso, más que elegir la H.

## 4 · Tiempo por frame del tracker (mediana, ms)

| Video | H estimada | H identidad | Estabilización |
|---|---|---|---|
| cctv_1 | 10.5 | 2.1 | 8.5 |
| cctv_2 | 10.5 | 2.5 | 8.2 |
| cctv_3 | 11.4 | 2.3 | 9.2 |
| cctv_4 | 15.5 | 5.6 | 10.2 |

La estabilización es **~80 % del tiempo del tracker**: se ahorran 8–10 ms por frame. Pero el detector (`yolo11n` en 4K a 1280 px) tarda unos 260 ms por frame, así que sobre el total el ahorro es de ~3 %.

## Para decidir

1. **La H no afecta los IDs** en estos videos, ni para bien ni para mal.
2. **Sí afecta "se mueve"**, con un balance mixto: la estimada protege a los quietos, la identidad capta mejor el movimiento hacia la cámara.
3. **El ahorro de tiempo es real en el tracker (8–10 ms) pero chico frente al detector.**

**Decisión (2026-12-10):** estabilización **encendida por defecto** en el perfil CCTV. Se adaptará más adelante según los requisitos de cada instalación CCTV.

Propuesta original: **dejar la estabilización encendida por defecto en el perfil CCTV.** Estos videos derivan, y las cámaras reales pueden vibrar con el viento o el tráfico. Además, agregar un interruptor `estabilizar` para cámaras **montadas de verdad**, donde se puede apagar para ahorrar tiempo. Revisarlo de nuevo cuando exista el "se mueve" con perspectiva, porque podría cambiar el balance del punto 2.
