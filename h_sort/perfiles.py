"""
perfiles.py — H-Sort: Homo-Sort v3 (D42) con perfiles por escenario
====================================================================

`comun.py` y `homo_sort.py` son copias SIN CAMBIOS del tracker congelado de la tesis (D42, commit 703d95a del repo
ByteTracker). Este archivo solo los EXTIENDE: agrega interruptores que vienen apagados, de modo que el perfil `dron`
es exactamente Homo-Sort v3 (lo comprueba `pruebas_perfiles.py`).

Perfiles (detalle y evidencia en ../perfil_cctv.md):

    dron  · Homo-Sort v3 tal cual (benchmark UAVDT).
    cctv  · cámara fija con personas: max_box_area_frac 0.60 · agnosticidad apagada · C7 estricta (OCR + ORU)
            · profundidad con pies coherentes y r autocalibrado en línea. Estabilización encendida.

Uso:
    from perfiles import crear_tracker
    tracker = crear_tracker(fps=25, perfil="cctv", nombres_clases=detector.names)
    tracks = tracker.actualizar(frame_bgr, detecciones_Nx6)
    # cualquier interruptor se puede cambiar:  crear_tracker(25, "cctv", nombres, c7=False)
"""
# ======================================================================
# IMPORTACIONES
# ======================================================================
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from comun import DecisorMovimiento, Escala, ids_sin_paralaje, iou_pad, warp_pts
from homo_sort import ConfigHomoSort, TrackerHomoSort, caja_a_xywh


# ======================================================================
# PARTE 1 · ConfigHSort y perfiles
# Qué hace : Los interruptores nuevos (apagados por defecto) y los valores de cada perfil
# ======================================================================
@dataclass
class ConfigHSort(ConfigHomoSort):
    # [C7] recuperación de OC-SORT: OCR (buscar al perdido por su última caja) + ORU (rehacer el Kalman al encontrarlo)
    c7: bool = False
    c7_iou: float = 0.30              # IoU mínimo en la ronda OCR (el de OC-SORT)
    c7_memoria_sec: float = 0.5       # segundos que se busca a un perdido por su última caja
    # [PROFUNDIDAD] "se mueve" hacia/desde la cámara: cambio de escala con pies coherentes (r autocalibrado en línea)
    profundidad: bool = False
    prof_umbral: float = 0.10         # |ln(alto final / alto inicial)| mínimo en la ventana (window_sec)
    prof_tol_r: float = 2.0           # Δpies/Δalto debe estar en [r/tol, r·tol]
    prof_calib_sec: float = 2.0       # segundos de detecciones para estimar r; luego se congela
    prof_calib_min: int = 30          # detecciones útiles mínimas para estimar r (si no, sigue juntando)
    prof_calib_conf: float = 0.5      # confianza mínima de las detecciones de calibración
    prof_borde_px: float = 2.0        # una caja a menos de esto del borde del frame no cuenta (alto recortado)
    prof_r: float = None              # r fijo (por ejemplo, el guardado de una instalación); None = autocalibrar


PERFILES = {
    "dron": {},
    "cctv": dict(max_box_area_frac=0.60, use_proposals=False, c7=True, profundidad=True),
}


def config_perfil(perfil="dron", **cambios):
    """ConfigHSort del perfil, con los cambios que se pidan encima."""
    if perfil not in PERFILES:
        raise ValueError(f"Perfil desconocido: {perfil!r}. Opciones: {sorted(PERFILES)}")
    return ConfigHSort(**{**PERFILES[perfil], **cambios})


def crear_tracker(fps, perfil="dron", nombres_clases=None, **cambios):
    return TrackerHSort(fps, config_perfil(perfil, **cambios), nombres_clases)


# ======================================================================
# PARTE 2 · Autocalibración del piso
# Qué hace : Estima r en  y_pies = y_horizonte + r·alto  (piso plano, personas de alto parecido; r ≈ alt. cámara / alt. persona)
# ======================================================================
def estimar_r(dets, alto_frame, conf_min=0.5, n_min=30, semilla=0, iteraciones=2000):
    """dets: lista de Nx6 [x1,y1,x2,y2,conf,clase]. Devuelve (r, y_horizonte, fracción de inliers, n) o None si faltan datos.
    Ajuste robusto: RANSAC sobre pares y mínimos cuadrados en los inliers (|residuo| < 0.25·alto)."""
    d = [np.asarray(x, np.float32).reshape(-1, 6) for x in dets if len(x)]
    if not d:
        return None
    d = np.vstack(d)
    d = d[(d[:, 4] >= conf_min) & (d[:, 3] < alto_frame - 5) & (d[:, 1] > 5)]
    h, y2 = d[:, 3] - d[:, 1], d[:, 3]
    if len(h) < n_min or np.ptp(h) < 20:
        return None
    rng, best = np.random.default_rng(semilla), (-1, 0.0, 0.0)
    for _ in range(iteraciones):
        i = rng.choice(len(h), 2, replace=False)
        if abs(h[i[0]] - h[i[1]]) < 20:
            continue
        r = (y2[i[0]] - y2[i[1]]) / (h[i[0]] - h[i[1]]); a = y2[i[0]] - r * h[i[0]]
        n_in = int((np.abs(y2 - (a + r * h)) < 0.25 * h).sum())
        if n_in > best[0]:
            best = (n_in, a, r)
    if best[0] < 2:
        return None
    inl = np.abs(y2 - (best[1] + best[2] * h)) < 0.25 * h
    a, r = np.linalg.lstsq(np.vstack([np.ones(inl.sum()), h[inl]]).T, y2[inl], rcond=None)[0]
    return float(r), float(a), float(inl.mean()), int(len(h))


def rectitud_1d(x):
    """|neto| / recorrido de una serie escalar, sobre 6 tramos (medianas). Como DecisorMovimiento._rectitud."""
    if len(x) < 6:
        return 1.0
    m = np.array([np.median(s) for s in np.array_split(np.asarray(x, float), 6)])
    rec = float(np.abs(np.diff(m)).sum())
    return abs(m[-1] - m[0]) / rec if rec > 1e-9 else 0.0


# ======================================================================
# PARTE 3 · DecisorProfundidad
# Qué hace : El decisor de siempre (lateral) + movimiento en profundidad con pies coherentes
# ======================================================================
class DecisorProfundidad(DecisorMovimiento):
    """Lateral: idéntico a DecisorMovimiento. Profundidad: en la ventana, el alto de la caja cambia > prof_umbral (ln) de
    forma sostenida, la caja no toca el borde y los pies se mueven en el mismo sentido con Δpies/Δalto ∈ [r/tol, r·tol]
    (cámara sobre un piso plano: Δpies ≈ r·Δalto). Sin r todavía, solo decide el lateral."""

    def __init__(self, cfg, fps, skip_ids=()):
        super().__init__(cfg, fps, skip_ids)
        self.r = cfg.prof_r
        self.hist = {}                                                   # id -> deque[(alto, y_pies, toca_borde)]
        self.marco = None                                                # (ancho, alto) del frame de trabajo

    def _profundidad(self, t, n):
        c = self.cfg
        if self.r is None:
            return False
        hh = list(self.hist.get(t.id, ()))[-n:]
        if len(hh) < 6:
            return False
        hs = np.array([x[0] for x in hh]); pies = np.array([x[1] for x in hh]); bordes = [x[2] for x in hh]
        k = max(1, len(hs) // 5)
        if any(bordes[:k]) or any(bordes[-k:]):
            return False
        h0, h1 = float(np.median(hs[:k])), float(np.median(hs[-k:]))
        if abs(np.log(h1 / max(h0, 1e-6))) <= c.prof_umbral:
            return False
        if rectitud_1d(np.log(np.maximum(hs, 1e-6))) < c.min_straightness:
            return False
        dh, dp = h1 - h0, float(np.median(pies[-k:]) - np.median(pies[:k]))
        q = dp / dh if abs(dh) > 1e-6 else 0.0
        return self.r / c.prof_tol_r <= q <= self.r * c.prof_tol_r

    def actualizar(self, tracks, H_ok):
        c = self.cfg
        W0, H0 = self.marco
        b_px = c.prof_borde_px
        for t in tracks:                                                 # historial de alto y pies (una entrada por detección)
            b = t.box
            borde = b[0] <= b_px or b[1] <= b_px or b[2] >= W0 - b_px or b[3] >= H0 - b_px
            self.hist.setdefault(t.id, deque(maxlen=self.W + 1)).append((float(b[3] - b[1]), float(b[3]), bool(borde)))
        # --- desde aquí, igual que DecisorMovimiento.actualizar, con `or prof` en el criterio ---
        if not H_ok:
            return
        disps = []
        for t in tracks:
            n = min(len(t.pts), self.W + 1)
            if n < max(5, int(0.5 * self.W)):
                t.disp = 0.0; t.vec = np.zeros(2, np.float32); t.par = False; continue
            p = t.pts[-n:]; k = max(1, n // 5)
            t.vec = (np.median(p[-k:], 0) - np.median(p[:k], 0)).astype(np.float32)
            t.disp = float(np.linalg.norm(t.vec))
            disps.append(t.disp)
        self.thr = c.min_move_px
        if c.adaptive and len(disps) >= 5:
            med = np.median(disps); mad = np.median(np.abs(np.array(disps) - med)) * 1.4826
            self.thr = float(min(max(c.min_move_px, med + c.mad_k * mad), c.max_adaptive_px))
        for t in tracks:
            n = min(len(t.pts), self.W + 1)
            if len(t.pts) < max(5, int(0.5 * self.W)):
                continue
            t.straight = self._rectitud(t.pts[-n:])
            size = float(np.sqrt(max((t.box[2] - t.box[0]) * (t.box[3] - t.box[1]), 1.0)))
            thr_t = max(self.thr, c.rel_move * size)
            bw, bh = t.box[2] - t.box[0], t.box[3] - t.box[1]
            estructura = t.cls < 0 and max(bw, bh) / max(min(bw, bh), 1.0) > c.max_unknown_aspect
            t.lat = t.disp > thr_t and t.straight >= c.min_straightness
            t.prof = self._profundidad(t, n)
            raw = (t.lat or t.prof) and not estructura
            t.par = False
            if raw and c.parallax_filter and t.cls not in self.skip_ids and self._es_paralaje(t, n):
                raw, t.par = False, True
                t.par_frames += 1
            if raw:
                t.on_cnt += 1; t.off_cnt = 0
            else:
                t.off_cnt += 1; t.on_cnt = 0
            if not t.moving and t.on_cnt >= c.on_frames:
                t.moving = True; t.toggles += 1
            elif t.moving and t.off_cnt >= c.off_frames:
                t.moving = False; t.toggles += 1
            t.moving_frames += int(t.moving)
            t.max_disp = max(t.max_disp, t.disp)


# ======================================================================
# PARTE 4 · TrackerHSort
# Qué hace : TrackerHomoSort + C7 y profundidad, cada uno detrás de su interruptor
# ======================================================================
class TrackerHSort(TrackerHomoSort):
    """Con c7=False y profundidad=False se comporta exactamente como TrackerHomoSort (D42)."""
    nombre = "h_sort"

    def __init__(self, fps, cfg=None, nombres_clases=None):
        super().__init__(fps, cfg or ConfigHSort(), nombres_clases)
        c = self.cfg
        if c.c7:
            self.oc_max = max(1, int(round(c.c7_memoria_sec * self.fps)))
        if c.profundidad:
            self.decisor = DecisorProfundidad(c, self.fps, ids_sin_paralaje(self.nombres_clases, c))
            self._calib = []
            self.r_info = None if c.prof_r is None else dict(r=c.prof_r, fuente="fijo")

    # ---- profundidad: marco y autocalibración en línea --------------
    def actualizar(self, frame_bgr, detecciones):
        c = self.cfg
        if c.profundidad:
            if self.escala is None:
                self.escala = Escala(c, frame_bgr.shape)
            self.decisor.marco = (self.escala.ww, self.escala.wh)
            if self.decisor.r is None:
                d = np.asarray(detecciones if detecciones is not None else [], np.float32).reshape(-1, 6)
                if len(d):
                    self._calib.append(d)
                if self.frame + 1 >= int(round(c.prof_calib_sec * self.fps)) and self._calib:
                    est = estimar_r(self._calib, frame_bgr.shape[0], conf_min=c.prof_calib_conf, n_min=c.prof_calib_min)
                    if est is not None:                                  # si faltan datos, sigue juntando
                        self.decisor.r = est[0]
                        self.r_info = dict(r=est[0], horizonte=est[1], inliers=est[2], n=est[3], frame=self.frame,
                                           fuente="autocalibrado")
                        self._calib = []
        salida = super().actualizar(frame_bgr, detecciones)
        if c.profundidad:                                                # olvidar el historial de los tracks que ya murieron
            existen = {t.id for t in self.tracks}
            self.decisor.hist = {k: v for k, v in self.decisor.hist.items() if k in existen}
        return salida

    # ---- C7 ----------------------------------------------------------
    def seguir(self, dets, H, H_ok):
        if not self.cfg.c7:
            return super().seguir(dets, H, H_ok)
        c = self.cfg
        self._predecir(H, H_ok)
        fuertes = dets[dets[:, 4] >= c.conf_high] if len(dets) else dets
        debiles = dets[(dets[:, 4] >= c.conf_low) & (dets[:, 4] < c.conf_high)] if len(dets) else dets
        confirmados = [t for t in self.tracks if t.hits >= c.min_hits]
        tentativos = [t for t in self.tracks if t.hits < c.min_hits]
        pares, sin_det, det_libres = self._asociar(confirmados, fuertes, c.match_iou, fusion=True)
        for i, j in pares:
            self._corregir(confirmados[i], fuertes[j])
        resto = [confirmados[i] for i in sin_det]
        pares2, _, _ = self._asociar(resto, debiles, c.match_iou_debil)
        for i, j in pares2:
            self._corregir(resto[i], debiles[j])
        con_det = {confirmados[i].id for i, _ in pares} | {resto[i].id for i, _ in pares2}
        # OCR: confirmados sin pareja y perdidos hace poco, por su ÚLTIMA OBSERVACIÓN, contra las fuertes sobrantes
        sueltos = [t for t in confirmados if t.id not in con_det and t.miss <= self.oc_max]
        libres = fuertes[det_libres] if len(det_libres) else fuertes[:0]
        pares_oc, _, libres_oc = self._asociar(sueltos, libres, c.c7_iou, cajas=[t.obs for t in sueltos])
        for i, j in pares_oc:
            self._corregir(sueltos[i], libres[j])
        con_det |= {sueltos[i].id for i, _ in pares_oc}
        det_libres = [det_libres[j] for j in libres_oc]
        muertos = set()
        if tentativos:
            libres = fuertes[det_libres] if len(det_libres) else fuertes[:0]
            pares3, _, libres3 = self._asociar(tentativos, libres, c.match_iou_tentativo, fusion=True)
            for i, j in pares3:
                self._corregir(tentativos[i], libres[j])
            con_det |= {tentativos[i].id for i, _ in pares3}
            det_libres = [det_libres[j] for j in libres3]
            muertos = {t.id for t in tentativos if t.id not in con_det}
        for t in self.tracks:
            if t.id not in con_det:
                t.miss += 1
        for j in det_libres:
            self.tracks.append(self._nuevo(fuertes[j]))
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss and t.id not in muertos]
        self._deduplicar()
        return [t for t in self.tracks if t.hits >= c.min_hits and t.miss == 0]

    def _predecir(self, H, H_ok):
        super()._predecir(H, H_ok)
        if self.cfg.c7:                                                  # la última observación y su estado viajan con H
            for t in self.tracks:
                t.obs = warp_pts(H, [t.obs[:2], t.obs[2:]]).reshape(-1)
                t.kf_obs = self.kalman.estabilizar(*t.kf_obs, H)

    def _asociar(self, tracks, dets, umbral, fusion=False, cajas=None):
        if cajas is None:
            return super()._asociar(tracks, dets, umbral, fusion)
        if not tracks or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = iou_pad(np.array(cajas), dets[:, :4], self.cfg.box_pad)
        if fusion:
            iou = iou * dets[None, :, 4]
        r, cc = linear_sum_assignment(1 - iou)
        pares = [(i, j) for i, j in zip(r, cc) if iou[i, j] >= umbral]
        mi = {i for i, _ in pares}; mj = {j for _, j in pares}
        return pares, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(dets)) if j not in mj]

    def _corregir(self, t, det):
        if self.cfg.c7 and t.miss > 0:                                   # ORU: vuelve tras `miss` frames sin verlo
            kf = self.kalman
            z = caja_a_xywh(det[:4])
            m, P = t.kf_obs
            z0, n = caja_a_xywh(t.obs), t.miss + 1
            for k in range(1, n):                                        # trayectoria virtual lineal entre z0 y z
                m, P = kf.corregir(*kf.predecir(m, P), z0 + (z - z0) * k / n)
            t.kf = kf.predecir(m, P)
        super()._corregir(t, det)
        if self.cfg.c7:
            t.obs, t.kf_obs = det[:4].astype(np.float64).copy(), t.kf

    def _nuevo(self, det):
        t = super()._nuevo(det)
        if self.cfg.c7:
            t.obs, t.kf_obs = det[:4].astype(np.float64).copy(), t.kf
        return t
