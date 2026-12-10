"""
homo_sort.py — HOMO-SORT v3: estabilización con H + Kalman (x, y, w, h) + asociación por IoU
===========================================================================================

Es el tracker propio de la comparativa en su versión congelada (D42 = A4 de D37 + C2 + C5, elegido en ajuste por D41).
Las versiones anteriores (v1, v2/A4 y las opciones de diagnóstico C1-C7) quedan como histórico en `tracker_propio.py`.

Qué lo distingue de ByteTrack:
  ByteTrack predice dónde estará cada objeto con un Kalman de velocidad constante EN LA IMAGEN. Desde un dron eso falla:
  si la cámara gira o avanza, todo se desplaza en la imagen aunque esté quieto y la predicción apunta al lugar equivocado.
  Aquí, ANTES de predecir, el estado del Kalman de cada track se lleva al frame actual con la homografía H de la cámara
  (estabilización). El Kalman solo tiene que explicar el movimiento PROPIO del objeto.

Pipeline de un frame (TrackerHomoSort.actualizar):

    frame + detecciones
      1. Escala ............. frame original -> resolución de trabajo                          (comun.Escala)
      2. Estabilización ..... H = cómo se movió la cámara desde el frame anterior             (comun.Estabilizador)
      3. Entrada ............ detecciones a trabajo, sin cajas gigantes, + propuestas         (comun.EntradaDetecciones)
      4. Predicción ......... cada track: historial y Kalman al frame actual con H, y Kalman avanza un frame
      5. Asociación ......... IoU sin compuerta de clase, en tres rondas:
                              a) tracks confirmados con detecciones fuertes (IoU × confianza)
                              b) confirmados sin pareja con detecciones débiles (IoU ≥ 0.5)
                              c) tracks tentativos con las fuertes sobrantes (un tentativo sin pareja muere)
      6. Corrección ......... Kalman corrige con la detección; nacen tracks (solo fuertes); mueren los perdidos;
                              se borran duplicados (un track activo encima de uno perdido: se queda el más viejo)
      7. ¿Se mueve? ......... desplazamiento estabilizado en 1 s, rectitud, paralaje, histéresis (comun.DecisorMovimiento)
      8. Salida ............. tracks confirmados en píxeles originales                         (comun.TrackSalida)

Uso:
    from homo_sort import TrackerHomoSort
    tracker = TrackerHomoSort(fps=30, nombres_clases=detector.names)
    tracks = tracker.actualizar(frame_bgr, detecciones_Nx6)

Por qué cada pieza: docs/cambios-homo-sort-v3.md y benchmark/DECISIONS.md (D35-D42).
"""
# ======================================================================
# IMPORTACIONES
# Qué hace : Carga las librerías y las piezas comunes
# ¿Se toca? : No
# ======================================================================
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from comun import (Config, Cronometro, DecisorMovimiento, EntradaDetecciones, Escala, Estabilizador, Track, a_salida,
                   ids_sin_paralaje, iou_pad, warp_pts)


# ======================================================================
# PARTE 1 · ConfigHomoSort
# Qué hace : Parámetros propios de este tracker (los comunes están en comun.Config)
# ¿Se toca? : SÍ — [ASOCIACION]. [KALMAN] no: son los de BoT-SORT
# ======================================================================
@dataclass
class ConfigHomoSort(Config):
    # [ASOCIACION] cómo se une una detección con un track
    match_iou: float = 0.20        # IoU mínimo (con cajas infladas) en la ronda fuerte, sobre IoU × confianza
    box_pad: float = 3.0           # px con que se inflan las cajas para el IoU (objetos pequeños)
    match_iou_debil: float = 0.5   # IoU mínimo en la ronda débil (ByteTrack)
    match_iou_tentativo: float = 0.3  # IoU × confianza mínimo para continuar un track tentativo (ByteTrack)
    dedup_iou: float = 0.85        # activo vs perdido con IoU > dedup_iou → se borra el más joven (Ultralytics)
    # [KALMAN] valores por defecto de BoT-SORT (KalmanFilterXYWH). NO ajustarlos con los videos de evaluación
    kf_std_pos: float = 1 / 20     # ruido de posición, como fracción del ancho (x, w) o del alto (y, h)
    kf_std_vel: float = 1 / 160    # ruido de velocidad, ídem


# ======================================================================
# PARTE 2 · KalmanXYWH
# Qué hace : Filtro de Kalman de velocidad constante sobre la caja, con la compensación de cámara (estabilizar)
# ¿Se toca? : No
# ======================================================================
def caja_a_xywh(b):
    """[x1,y1,x2,y2] -> [centro x, centro y, ancho, alto] (estado de BoT-SORT)."""
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], 1e-3), max(b[3] - b[1], 1e-3)], np.float64)


def xywh_a_caja(z):
    """[centro x, centro y, ancho, alto] -> [x1,y1,x2,y2]."""
    w, h = max(z[2], 1e-3), max(z[3], 1e-3)
    return np.array([z[0] - w / 2, z[1] - h / 2, z[0] + w / 2, z[1] + h / 2], np.float32)


class KalmanXYWH:
    """Estado (x, y, w, h, vx, vy, vw, vh): centro, ancho, alto y sus velocidades (px/frame). Mismo modelo y ruidos que
    BoT-SORT (el ruido de x y w escala con w, el de y y h con h); lo único nuevo es `estabilizar`.
    Ancho y alto por separado siguen el cambio de aspecto de un vehículo que gira visto desde arriba."""

    def __init__(self, std_pos=1 / 20, std_vel=1 / 160):
        self.F = np.eye(8); self.F[:4, 4:] = np.eye(4)      # transición: posición += velocidad (1 frame)
        self.Hm = np.eye(4, 8)                               # se observa (x, y, w, h), no la velocidad
        self.wp, self.wv = std_pos, std_vel

    def _ruido(self, mean):
        """(σ posición, σ velocidad) de cada componente: ∝ w en x y w, ∝ h en y y h."""
        w, h = mean[2], mean[3]
        return self.wp * np.array([w, h, w, h]), self.wv * np.array([w, h, w, h])

    def iniciar(self, z):
        """Estado inicial a partir de la primera detección: velocidad 0 con mucha incertidumbre."""
        m = np.r_[z, np.zeros(4)]
        sp, sv = self._ruido(m)
        return m, np.diag(np.square(np.r_[2 * sp, 10 * sv]))

    @staticmethod
    def estabilizar(mean, cov, H):
        """Lleva el estado al frame actual con la homografía H (compensación de cámara).
        Centro: H completa. Velocidad y covarianza: parte lineal A. Ancho, alto y sus velocidades: escala sqrt(|det A|)."""
        A = H[:2, :2] / H[2, 2]                              # parte lineal (local) de H
        s = float(np.sqrt(abs(np.linalg.det(A))))            # cambio de escala (zoom / cambio de altura)
        J = np.eye(8)
        J[0:2, 0:2] = A; J[4:6, 4:6] = A                     # posición y velocidad
        for k in (2, 3, 6, 7):
            J[k, k] = s                                      # tamaño y su velocidad
        m = J @ mean
        m[:2] = warp_pts(H, mean[:2])[0]                     # el centro, con la homografía exacta
        return m, J @ cov @ J.T

    def predecir(self, mean, cov):
        """Avanza un frame (movimiento PROPIO del objeto)."""
        std = np.r_[self._ruido(mean)]
        return self.F @ mean, self.F @ cov @ self.F.T + np.diag(np.square(std))

    def corregir(self, mean, cov, z):
        """Corrige el estado con una detección z."""
        R = np.diag(np.square(self._ruido(mean)[0]))         # ruido de la medida
        S = self.Hm @ cov @ self.Hm.T + R                    # covarianza de la innovación
        K = cov @ self.Hm.T @ np.linalg.inv(S)               # ganancia de Kalman
        return mean + K @ (z - self.Hm @ mean), cov - K @ S @ K.T


# ======================================================================
# PARTE 3 · TrackerHomoSort
# Qué hace : El pipeline completo de un frame (pasos 1-8 del encabezado), en una sola clase
# ¿Se toca? : No (parámetros en ConfigHomoSort)
# ======================================================================
class TrackerHomoSort:
    nombre = "homo_sort"

    def __init__(self, fps, cfg=None, nombres_clases=None):
        self.cfg = cfg or ConfigHomoSort()
        self.fps = float(fps)
        self.nombres_clases = dict(nombres_clases or {})
        c = self.cfg
        # piezas del pipeline
        self.escala = None                                   # se crea con el primer frame (paso 1)
        self.estabilizador = Estabilizador(c)                # paso 2
        self.entrada = EntradaDetecciones(c, fps)            # paso 3
        self.kalman = KalmanXYWH(c.kf_std_pos, c.kf_std_vel) # pasos 4 y 6
        self.decisor = DecisorMovimiento(c, fps, ids_sin_paralaje(self.nombres_clases, c))   # paso 7
        # estado
        self.tracks, self.nid, self.frame = [], 1, 0
        self.max_miss = max(2, int(round(c.max_miss_sec * fps)))     # frames sin detección antes de borrar un track
        self.maxlen = int(round(c.window_sec * fps)) + 1             # largo del historial (ventana de movimiento)
        self.cron = Cronometro()
        self.H, self.H_ok = np.eye(3), True                  # última H (diagnóstico)

    @property
    def tiempos_ms(self):
        return self.cron.ms

    @property
    def ids_emitidos(self):
        """IDs creados en total (incluye los que nunca se confirmaron)."""
        return self.nid - 1

    def actualizar(self, frame_bgr, detecciones):
        """frame_bgr: frame ORIGINAL. detecciones: Nx6 [x1,y1,x2,y2,conf,clase] en píxeles del frame original.
        Devuelve la lista de TrackSalida confirmados en este frame."""
        self.cron.inicio()
        # 1. Escala
        if self.escala is None:
            self.escala = Escala(self.cfg, frame_bgr.shape)
        _, gray = self.escala.frame(frame_bgr)
        self.cron.marca("escala")
        # 2. Estabilización
        H, ok = self.estabilizador.paso(gray)
        self.H, self.H_ok = H, ok
        self.cron.marca("estabilizacion")
        # 3. Entrada
        dets = self.entrada.preparar(detecciones, self.escala, gray, H, ok)
        self.cron.marca("entrada")
        # 4-6. Tracking
        confirmados = self.seguir(dets, H, ok)
        self.cron.marca("tracking")
        # 7. ¿Se mueve?
        self.decisor.actualizar(confirmados, ok)
        self.cron.marca("movimiento")
        # 8. Salida
        self.frame += 1
        return a_salida(confirmados, self.escala, self.nombres_clases)

    def seguir(self, dets, H, H_ok):
        """Pasos 4-6 sobre detecciones ya en píxeles de trabajo. Devuelve los Track confirmados de este frame."""
        c = self.cfg
        self._predecir(H, H_ok)                                          # 4
        fuertes = dets[dets[:, 4] >= c.conf_high] if len(dets) else dets
        debiles = dets[(dets[:, 4] >= c.conf_low) & (dets[:, 4] < c.conf_high)] if len(dets) else dets
        confirmados = [t for t in self.tracks if t.hits >= c.min_hits]
        tentativos = [t for t in self.tracks if t.hits < c.min_hits]
        pares, sin_det, det_libres = self._asociar(confirmados, fuertes, c.match_iou, fusion=True)   # 5a
        for i, j in pares:
            self._corregir(confirmados[i], fuertes[j])                   # 6
        resto = [confirmados[i] for i in sin_det]
        pares2, _, _ = self._asociar(resto, debiles, c.match_iou_debil)  # 5b
        for i, j in pares2:
            self._corregir(resto[i], debiles[j])
        con_det = {confirmados[i].id for i, _ in pares} | {resto[i].id for i, _ in pares2}
        muertos = set()
        if tentativos:                                                   # 5c
            libres = fuertes[det_libres] if len(det_libres) else fuertes[:0]
            pares3, _, libres3 = self._asociar(tentativos, libres, c.match_iou_tentativo, fusion=True)
            for i, j in pares3:
                self._corregir(tentativos[i], libres[j])
            con_det |= {tentativos[i].id for i, _ in pares3}
            det_libres = [det_libres[j] for j in libres3]
            muertos = {t.id for t in tentativos if t.id not in con_det}  # un tentativo sin pareja muere ya
        for t in self.tracks:
            if t.id not in con_det:
                t.miss += 1                                              # sigue vivo con su predicción hasta max_miss
        for j in det_libres:
            self.tracks.append(self._nuevo(fuertes[j]))                  # nacen solo con detecciones fuertes
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss and t.id not in muertos]   # mueren los perdidos
        self._deduplicar()
        return [t for t in self.tracks if t.hits >= c.min_hits and t.miss == 0]

    def _deduplicar(self):
        """remove_duplicate_stracks de Ultralytics: un track con detección en este frame y uno perdido con IoU >
        dedup_iou son el mismo vehículo; se borra el de menos vida (last − first). Empate: se borra el activo."""
        activos = [t for t in self.tracks if t.miss == 0]
        perdidos = [t for t in self.tracks if t.miss > 0]
        if not activos or not perdidos:
            return
        iou = iou_pad(np.array([t.box for t in activos]), np.array([t.box for t in perdidos]), 0.0)
        borrar = set()
        for p, q in zip(*np.where(iou > self.cfg.dedup_iou)):
            a, b = activos[p], perdidos[q]
            borrar.add(b.id if a.last - a.first > b.last - b.first else a.id)
        self.tracks = [t for t in self.tracks if t.id not in borrar]

    # ---- paso 4 -------------------------------------------------------
    def _predecir(self, H, H_ok):
        """Cada track: historial al frame actual (para el paso 7), Kalman al frame actual con H (ESTABILIZACIÓN) y
        Kalman un frame hacia adelante (movimiento propio). La asociación usa la caja PREDICHA."""
        for t in self.tracks:
            t.warp(H, H_ok)
            t.kf = self.kalman.predecir(*self.kalman.estabilizar(*t.kf, H))
            t.box = xywh_a_caja(t.kf[0][:4])

    # ---- paso 5 -------------------------------------------------------
    def _asociar(self, tracks, dets, umbral, fusion=False):
        """IoU (cajas infladas box_pad) + asignación óptima (húngaro), sin compuerta de clase (el detector duda entre
        car y van en el mismo vehículo). fusion: IoU × confianza. Solo valen parejas con valor >= umbral.
        Devuelve (pares (i track, j det), tracks sin pareja, detecciones sin pareja)."""
        if not tracks or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = iou_pad(np.array([t.box for t in tracks]), dets[:, :4], self.cfg.box_pad)
        if fusion:
            iou = iou * dets[None, :, 4]
        r, cc = linear_sum_assignment(1 - iou)
        pares = [(i, j) for i, j in zip(r, cc) if iou[i, j] >= umbral]
        mi = {i for i, _ in pares}; mj = {j for _, j in pares}
        return pares, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(dets)) if j not in mj]

    # ---- paso 6 -------------------------------------------------------
    def _corregir(self, t, det):
        """Kalman corrige con la detección; el track guarda la caja FILTRADA (como Ultralytics) y la clase/conf de la detección."""
        t.kf = self.kalman.corregir(*t.kf, caja_a_xywh(det[:4]))
        f = det.astype(np.float32).copy()
        f[:4] = xywh_a_caja(t.kf[0][:4])
        t.update(f, self.frame)

    def _nuevo(self, det):
        c = self.cfg
        t = Track(self.nid, det, self.frame, self.maxlen, c.cls_min_conf, c.cls_min_hits)
        t.kf = self.kalman.iniciar(caja_a_xywh(det[:4]))
        self.nid += 1
        return t


# ======================================================================
# PARTE 4 · Prueba
# Qué hace : Comprueba la estabilización del Kalman, el paneo, la clase, los tentativos y los duplicados
# ¿Se toca? : No — se ejecuta con  python homo_sort.py
# ======================================================================
def selftest():
    caja = lambda x, conf=0.9, k=0: np.array([[x, 100, x + 30, 120, conf, k]], np.float32)
    vacio = np.zeros((0, 6), np.float32)

    def correr(dets, Hs=None):
        trk = TrackerHomoSort(30.0, ConfigHomoSort(use_proposals=False))
        for f, d in enumerate(dets):
            out = trk.seguir(d, np.eye(3) if Hs is None else Hs[f], True); trk.frame += 1
        return trk, out

    kf = KalmanXYWH()
    m, P = kf.iniciar(caja_a_xywh([90, 40, 110, 60]))
    m[4:6] = [3.0, 0.0]                                                  # el objeto avanza 3 px/frame en x
    mt, _ = kf.estabilizar(m, P, np.array([[1, 0, 10], [0, 1, -5], [0, 0, 1]], np.float64))
    assert np.allclose(mt[:4], [110, 45, 20, 20]) and np.allclose(mt[4:6], [3, 0]), "traslación"
    mz, _ = kf.estabilizar(m, P, np.diag([2.0, 2.0, 1.0]))
    assert np.allclose(mz[:4], [200, 100, 40, 40]) and np.allclose(mz[4:6], [6, 0]), "zoom"
    # objeto QUIETO en el suelo con el dron en paneo de 14 px/frame: un solo ID
    dets = [np.array([[200 + 14 * f, 100, 212 + 14 * f, 112, 0.9, 0]], np.float32) for f in range(60)]
    Hs = [np.array([[1, 0, 14 if f else 0], [0, 1, 0], [0, 0, 1]], np.float64) for f in range(60)]
    trk, out = correr(dets, Hs)
    assert trk.ids_emitidos == 1 and len(out) == 1, "paneo"
    # el detector duda car/van en el mismo auto: sin compuerta de clase sigue siendo un ID
    trk, _ = correr([caja(100 + f, k=0 if f < 20 or f % 2 else 2) for f in range(40)])
    assert trk.ids_emitidos == 1, "clase"
    # un tentativo que pierde la detección muere y renace con otro ID (ByteTrack)
    trk, _ = correr([caja(100), caja(101), vacio] + [caja(103 + f) for f in range(10)])
    assert trk.ids_emitidos == 2, "tentativo"
    # un perdido viejo y un activo nuevo encima del mismo vehículo: queda el viejo
    trk = TrackerHomoSort(30.0, ConfigHomoSort(use_proposals=False))
    viejo, nuevo = trk._nuevo(caja(100)[0]), trk._nuevo(caja(101)[0])
    viejo.first, viejo.last, viejo.miss, nuevo.first, nuevo.last = 0, 20, 3, 22, 22
    trk.tracks = [viejo, nuevo]; trk._deduplicar()
    assert [t.id for t in trk.tracks] == [viejo.id], "duplicados"
    print("homo_sort OK | Kalman xywh estabilizado (traslación y zoom) | paneo de 14 px/frame -> 1 ID"
          " | car/van alternado -> 1 ID | tentativo sin pareja muere | duplicado borrado, queda el viejo")


if __name__ == "__main__":
    selftest()
