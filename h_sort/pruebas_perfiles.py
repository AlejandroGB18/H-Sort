"""
pruebas_perfiles.py — comprueba H-Sort (perfiles.py)
=====================================================

    python h_sort/pruebas_perfiles.py            # pruebas sintéticas (rápidas, no necesitan nada)
    python h_sort/pruebas_perfiles.py --videos   # + pruebas con videos CCTV (necesitan los datos locales, ver DATOS)

1. Sintéticas: el selftest de Homo-Sort v3; perfil `dron` == TrackerHomoSort; C7; profundidad; autocalibración.
2. Con videos:
   a) perfil `dron` == TrackerHomoSort (D42) en los 4 videos: mismas cajas, IDs, clases y marcas de movimiento.
   b) Regresión de C7: perfil `cctv` (con agnosticidad encendida y sin profundidad) == la corrida `caja_abierta_c7_estricto`
      de demo_personas_homo_sort_c7.ipynb (historial del repo, PR #1).
   c) Regresión de la profundidad: perfil `cctv` sin C7 == la variante `linea_2s` de prueba_mov_perspectiva.ipynb (PR #2).
   Las pruebas que no encuentran sus datos se omiten.
"""
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import homo_sort
from homo_sort import ConfigHomoSort, TrackerHomoSort
from perfiles import ConfigHSort, TrackerHSort, config_perfil, crear_tracker, estimar_r

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
# Datos locales (no están en el repo): videos cctv_*.mp4 y las salidas/cachés de las pruebas que dieron origen al perfil.
# Por defecto en <repo>/_local; se puede cambiar con la variable de entorno HSORT_DATOS.
DATOS = Path(os.environ.get("HSORT_DATOS", RAIZ / "_local"))
HISTORIAL = DATOS / "historial"
NOMBRES = {0: "person"}


# ======================================================================
# 1 · Pruebas sintéticas
# ======================================================================
def caja(x, y=100, w=30, h=60, conf=0.9, k=0):
    return np.array([[x, y, x + w, y + h, conf, k]], np.float32)


VACIO = np.zeros((0, 6), np.float32)


def correr_seguir(trk, dets, Hs=None):
    """Solo los pasos 4-6 (seguir) + decisor, sin imagen."""
    trk.escala = trk.escala or __import__("comun").Escala(trk.cfg, (540, 960, 3))
    if hasattr(trk.decisor, "marco"):
        trk.decisor.marco = (trk.escala.ww, trk.escala.wh)
    salidas = []
    for f, d in enumerate(dets):
        H = np.eye(3) if Hs is None else Hs[f]
        out = trk.seguir(d, H, True)
        trk.decisor.actualizar(out, True)
        salidas.append([(t.id, *np.round(t.box, 3), t.moving) for t in out])
        trk.frame += 1
    return trk, salidas


def prueba_sinteticas():
    homo_sort.selftest()
    # dron == TrackerHomoSort en secuencias con paneo, huecos y clases alternadas
    secuencias = {
        "paneo": ([np.array([[200 + 14 * f, 100, 212 + 14 * f, 112, 0.9, 0]], np.float32) for f in range(60)],
                  [np.array([[1, 0, 14 if f else 0], [0, 1, 0], [0, 0, 1]], np.float64) for f in range(60)]),
        "hueco": ([caja(100 + 4 * f) for f in range(10)] + [VACIO] * 12 + [caja(136) for _ in range(8)], None),
        "dos": ([np.vstack([caja(100 + 3 * f), caja(400 - 3 * f, k=2)]) for f in range(80)], None),
    }
    for nombre, (dets, Hs) in secuencias.items():
        _, a = correr_seguir(TrackerHomoSort(30.0, ConfigHomoSort(use_proposals=False), NOMBRES), dets, Hs)
        _, b = correr_seguir(TrackerHSort(30.0, config_perfil("dron", use_proposals=False), NOMBRES), dets, Hs)
        assert a == b, f"dron != D42 en '{nombre}'"
    # C7: la persona avanza 4 px/frame, el detector la pierde 10 frames y reaparece donde se detuvo
    dets = [caja(100 + 4 * f) for f in range(10)] + [VACIO] * 10 + [caja(136) for _ in range(8)]
    sin, _ = correr_seguir(TrackerHSort(30.0, config_perfil("dron", use_proposals=False), NOMBRES), dets)
    con, _ = correr_seguir(TrackerHSort(30.0, config_perfil("dron", use_proposals=False, c7=True), NOMBRES), dets)
    assert sin.ids_emitidos == 2 and con.ids_emitidos == 1, (sin.ids_emitidos, con.ids_emitidos)
    assert abs(con.tracks[0].kf[0][4]) < 1.0, "ORU: la velocidad se corrige al reencontrarla"
    # C7 con memoria de 0.5 s: un hueco de 25 frames (0.83 s a 30 fps) ya no se recupera por la última caja
    dets = [caja(100 + 4 * f) for f in range(10)] + [VACIO] * 25 + [caja(136) for _ in range(8)]
    lejos, _ = correr_seguir(TrackerHSort(30.0, config_perfil("dron", use_proposals=False, c7=True), NOMBRES), dets)
    assert lejos.ids_emitidos == 2, lejos.ids_emitidos

    # profundidad (r fijo = 0.5): acercarse con pies coherentes sí; levantar los brazos (pies quietos) no; quieto no
    def persona(crece, r_pies, n=60):
        out = []
        for f in range(n):
            h = 100 * (1 + crece * f / 30); y2 = 350 + r_pies * (h - 100)
            out.append(np.array([[480 - 0.2 * h, y2 - h, 480 + 0.2 * h, y2, 0.9, 0]], np.float32))
        return out

    def se_mueve(dets, **kw):
        trk, s = correr_seguir(TrackerHSort(30.0, config_perfil("dron", use_proposals=False, **kw), NOMBRES), dets)
        return s[-1][0][-1]

    assert not se_mueve(persona(0.3, 0.5)), "D42 no ve el acercamiento (centro quieto)"
    assert se_mueve(persona(0.3, 0.5), profundidad=True, prof_r=0.5), "acercamiento con pies coherentes"
    assert not se_mueve(persona(0.3, 0.0), profundidad=True, prof_r=0.5), "brazos arriba: los pies no se mueven"
    assert not se_mueve(persona(0.3, 0.5), profundidad=True, prof_r=3.0), "cámara elevada (r=3): pies 6× más lentos de lo esperado"
    assert not se_mueve(persona(0.0, 0.5), profundidad=True, prof_r=0.5), "quieto"
    # autocalibración: y_pies = 300 + 1.5·alto con ruido
    rng = np.random.default_rng(1)
    h = rng.uniform(40, 300, 200); y2 = 300 + 1.5 * h + rng.normal(0, 3, 200)
    d = np.stack([np.full(200, 100.0), y2 - h, np.full(200, 140.0), y2, np.full(200, 0.9), np.zeros(200)], 1)
    r = estimar_r([d], 2160)[0]
    assert abs(r - 1.5) < 0.05, r
    assert estimar_r([d[:10]], 2160) is None, "con pocas detecciones no calibra"
    # interruptores apagados por defecto; perfiles
    assert not ConfigHSort().c7 and not ConfigHSort().profundidad
    c = config_perfil("cctv")
    assert (c.max_box_area_frac, c.use_proposals, c.c7, c.profundidad) == (0.60, False, True, True)
    print("sintéticas OK | selftest D42 | dron == D42 (paneo, hueco, dos objetos) | C7 recupera hueco de 10, no de 25"
          " | profundidad: acercamiento sí, brazos arriba no, pies incoherentes con la cámara no, quieto no"
          " | autocalibración r=%.2f" % r)


# ======================================================================
# 2 · Pruebas con videos
# ======================================================================
VIDEOS = {n: DATOS / "videos" / f"{n}.mp4" for n in ("cctv_1", "cctv_2", "cctv_3", "cctv_4")}
CACHE = HISTORIAL / "salidas_pruebas"


def correr_video(n, trk, dets):
    cap, filas, k = cv2.VideoCapture(str(VIDEOS[n])), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        for s in trk.actualizar(f, dets[k]):
            filas.append((k, s.id, *s.caja, s.conf, s.clase, s.en_movimiento))
        k += 1
    return pd.DataFrame(filas, columns=["frame", "id", "x1", "y1", "x2", "y2", "conf", "clase", "mov"])


def fps_de(n):
    return cv2.VideoCapture(str(VIDEOS[n])).get(cv2.CAP_PROP_FPS)


def prueba_videos():
    faltan = [n for n in VIDEOS if not VIDEOS[n].exists() or not (CACHE / f"dets_{n}.pkl").exists()]
    if faltan:
        print("videos: se omiten", faltan, "(faltan el video o su caché de detecciones)")
    dets = {n: pickle.load(open(CACHE / f"dets_{n}.pkl", "rb")) for n in VIDEOS if n not in faltan}

    # a) dron == D42
    for n, d in dets.items():
        a = correr_video(n, TrackerHomoSort(fps_de(n), ConfigHomoSort(), NOMBRES), d)
        b = correr_video(n, crear_tracker(fps_de(n), "dron", NOMBRES), d)
        assert a.equals(b), f"{n}: dron != D42"
        print(f"  a) {n}: perfil dron idéntico a D42 ({len(a)} filas, {a.id.nunique()} IDs, {a.mov.mean():.1%} en movimiento)")

    # b) regresión C7 contra el demo (caja_abierta_c7_estricto: agnosticidad ENCENDIDA, sin profundidad)
    for n in ("cctv_1", "cctv_2"):
        ref_p = HISTORIAL / "salidas" / "caja_abierta_c7_estricto" / f"{n}_homo_sort_oc_tracks.csv"
        if n not in dets or not ref_p.exists():
            continue
        ref = pd.read_csv(ref_p)
        out = correr_video(n, crear_tracker(fps_de(n), "cctv", NOMBRES, use_proposals=True, profundidad=False), dets[n])
        a = out[["frame", "id", "x1", "y1", "x2", "y2"]].assign(frame=out.frame + 1).values
        b = ref[["frame", "id", "x1", "y1", "x2", "y2"]].values
        assert a.shape == b.shape and np.allclose(a, b, atol=0.05), f"{n}: C7 no coincide con el demo"
        print(f"  b) {n}: C7 estricta idéntica al demo ({len(out)} filas, {out.id.nunique()} IDs)")

    # c) regresión de la profundidad contra prueba_mov_perspectiva (linea_2s: sin C7, agnosticidad apagada)
    res_p = HISTORIAL / "salidas_mov_perspectiva" / "resumen.csv"
    if res_p.exists():
        res = pd.read_csv(res_p)
        for n, d in dets.items():
            trk = crear_tracker(fps_de(n), "cctv", NOMBRES, c7=False)
            out = correr_video(n, trk, d)
            ref = res[(res.video == n) & (res.decisor == "linea_2s")].iloc[0]
            g = out.groupby("id").mov.mean()
            got = (len(g), int((g == 0).sum()), f"{out.mov.mean():.1%}")
            exp = (int(ref.tracks), int(ref.nunca_en_mov), ref.filas_mov)
            assert got == exp, f"{n}: profundidad {got} != notebook {exp}"
            print(f"  c) {n}: profundidad igual al notebook (tracks, nunca en mov, filas en mov) = {got} | r = {trk.r_info['r']:.2f}")
    print("videos OK")


if __name__ == "__main__":
    prueba_sinteticas()
    if "--videos" in sys.argv:
        prueba_videos()
