"""Prueba de humo de las capas de servicio (módulos 2 y 3). Uso:
    .venv\\Scripts\\python.exe app\\prueba_servicios.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import servicios_conduccion as sc  # noqa: E402
import servicios_recomendacion as sr  # noqa: E402

fallos = 0


def verificar(nombre, condicion, extra=""):
    global fallos
    print(f"[{'OK' if condicion else 'FAIL'}] {nombre} {extra}")
    fallos += 0 if condicion else 1


def medir(f, *a, **kw):
    t = time.perf_counter()
    r = f(*a, **kw)
    return r, time.perf_counter() - t


# ---------------- Módulo 2 ----------------
print("== Módulo 2 ==")
verificar("clases", len(sc.clases()) == 5, str(sc.clases()))
verificar("grupos de alerta", len(sc.grupos_alerta()["con_alerta"]) == 3)
verificar("umbral recomendado", sc.umbral_recomendado() == 0.30)
curva = sc.curva_umbral()
verificar("curva_umbral", len(curva) == 12, f"({len(curva)} filas)")
verificar("ejemplos() no falla", isinstance(sc.ejemplos(), list), f"({len(sc.ejemplos())} imágenes)")

rng = np.random.default_rng(0)
imagenes = {
    "ruido": Image.fromarray(rng.integers(0, 255, (384, 683, 3), dtype=np.uint8)),
    "color": Image.new("RGB", (300, 300), (120, 90, 60)),
}
for nombre in ("transfer", "cnn"):
    m, t = medir(sc.cargar_modelo, nombre, "cpu")
    print(f"  carga {nombre}: {t:.2f} s")
    for nimg, img in imagenes.items():
        r, t = medir(sc.predecir, img, m)
        verificar(f"{nombre}/{nimg}: probabilidades suman 1",
                  abs(sum(r["probabilidades"].values()) - 1) < 1e-5,
                  f"clase={r['clase']} P(alerta)={r['prob_alerta']:.3f} ({t*1000:.0f} ms)")
        verificar(f"{nombre}/{nimg}: decisión bool", isinstance(sc.decision_alerta(r["prob_alerta"], 0.3), bool))
        cam, t = medir(sc.gradcam, img, m)
        verificar(f"{nombre}/{nimg}: Grad-CAM", cam.size == (224, 224) and cam.mode == "RGB",
                  f"({t*1000:.0f} ms)")
    cam = sc.gradcam(imagenes["color"], m, clase="Otra actividad")
    verificar(f"{nombre}: Grad-CAM con clase indicada", cam.size == (224, 224))
verificar("caché de modelo", sc.cargar_modelo("transfer") is sc.cargar_modelo("transfer"))

# ---------------- Módulo 3 ----------------
print("== Módulo 3 ==")
_, t = medir(sr.cargar)
print(f"  carga: {t:.2f} s")
us = sr.usuarios()
verificar("usuarios", len(us) == 999, f"({len(us)})")
for uid in (int(us["UserID"].iloc[0]), int(us["UserID"].iloc[500])):
    h = sr.historial(uid)
    r, t = medir(sr.recomendar, uid, 10)
    vistos = set(h["DestinoID"])
    verificar(f"usuario {uid}: 10 recomendaciones sin vistos",
              len(r) == 10 and not (set(r["DestinoID"]) & vistos),
              f"(historial={len(h)}, {t*1000:.0f} ms, top={r['Destino'].iloc[0]})")
op = sr.opciones_preferencias()
verificar("opciones_preferencias", all(k in op for k in ("tipos", "genero", "adultos", "ninos")), str(op["tipos"]))
r, t = medir(sr.recomendar_perfil_nuevo,
             {"tipos": ["Playas", "Aventura"], "genero": "Femenino", "adultos": 2, "ninos": 2}, 10)
verificar("perfil nuevo", len(r) == 10, f"({t*1000:.0f} ms)")
verificar("perfil nuevo respeta preferencias", set(r["Tipo"]) <= {"Playa", "Aventura", "Naturaleza"},
          str(sorted(set(r["Tipo"]))))
print(r.to_string(index=False))

print("\nRESULTADO:", "TODO OK" if fallos == 0 else f"{fallos} FALLOS")
sys.exit(1 if fallos else 0)
