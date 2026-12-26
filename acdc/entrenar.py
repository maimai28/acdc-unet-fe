"""Entrena la U-Net y evalúa Dice y fracción de eyección en los pacientes de prueba.

Uso: python -m acdc.entrenar --datos RUTA_ACDC [--epocas 40]
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import affine_transform

from . import datos, metricas
from .modelo import UNet, perdida

SEMILLA = 2026
TINTA, TINTA_2, REJILLA, AZUL = "#191919", "#666666", "#e4e4e4", "#257de0"
COLORES = {metricas.VD: (0.145, 0.49, 0.878), metricas.MIOCARDIO: (0.957, 0.447, 0.188), metricas.VI: (0, 0.722, 0.58)}


def cortes(pacientes, ids):
    """Todos los cortes 2D (diástole y sístole) de los pacientes, en la malla común."""
    x, y = [], []
    for i in ids:
        for fase in ("ED", "ES"):
            f = datos.leer_fase(pacientes[i], fase)
            x.append(datos.a_malla_comun(datos.normalizar(f.imagen), f.espaciado, orden=1))
            y.append(datos.a_malla_comun(f.mascara, f.espaciado, orden=0))
    return np.concatenate(x).astype(np.float32), np.concatenate(y).astype(np.int64)


def aumentar(x, y, rng):
    """Rotación y escala al azar, reflejos y cambio de contraste. La misma geometría para imagen y máscara."""
    for i in range(len(x)):
        angulo, escala = rng.uniform(-np.pi, np.pi), rng.uniform(0.85, 1.15)
        c, s = np.cos(angulo) / escala, np.sin(angulo) / escala
        m = np.array([[c, -s], [s, c]])
        if rng.random() < 0.5:
            m[:, 1] *= -1
        centro = (np.array(x[i].shape) - 1) / 2
        corrimiento = centro - m @ (centro + rng.uniform(-8, 8, 2))
        x[i] = affine_transform(x[i], m, corrimiento, order=1, mode="nearest")
        y[i] = affine_transform(y[i], m, corrimiento, order=0)
        x[i] = x[i] * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
    return x, y


@torch.inference_mode()
def segmentar(red, fase, dispositivo):
    """Etiquetas predichas en la malla original del volumen."""
    x = datos.a_malla_comun(datos.normalizar(fase.imagen), fase.espaciado, orden=1).astype(np.float32)
    p = red(torch.from_numpy(x)[:, None].to(dispositivo)).softmax(dim=1).cpu().numpy()
    return datos.a_malla_original(p, fase.imagen.shape, fase.espaciado)


def evaluar(red, pacientes, ids, dispositivo):
    """Dice por estructura y FE manual y predicha, por paciente."""
    red.eval()
    filas = []
    for i in ids:
        fila = {"paciente": i, "grupo": datos.leer_info(pacientes[i])["grupo"]}
        volumenes = {}
        for fase in ("ED", "ES"):
            f = datos.leer_fase(pacientes[i], fase)
            pred = segmentar(red, f, dispositivo)
            for nombre, etiqueta in metricas.ESTRUCTURAS.items():
                fila[f"dice_{nombre}_{fase}"] = metricas.dice(pred, f.mascara, etiqueta)
            volumenes[fase] = [metricas.volumen_ml(m, metricas.VI, f.espaciado) for m in (f.mascara, pred)]
        for k, quien in enumerate(("manual", "predicha")):
            edv, esv = volumenes["ED"][k], volumenes["ES"][k]
            # Si la red no encuentra el VI en diástole no hay FE: se reporta como nula, no se inventa
            fila[f"fe_{quien}"] = metricas.fraccion_eyeccion(edv, esv) if edv > 0 else None
        filas.append(fila)
    return filas


def resumir(filas):
    resumen = {f"dice_{n}": float(np.mean([f[f"dice_{n}_{fase}"] for f in filas for fase in ("ED", "ES")]))
               for n in metricas.ESTRUCTURAS}
    pares = [(f["fe_predicha"], f["fe_manual"]) for f in filas if f["fe_predicha"] is not None]
    dif = np.array([a - b for a, b in pares])
    resumen |= {"fe_error_absoluto_medio": float(np.abs(dif).mean()), "fe_sesgo": float(dif.mean()),
                "fe_desviacion": float(dif.std(ddof=1)), "pacientes_sin_fe": len(filas) - len(pares)}
    return resumen


def bland_altman(filas, resumen, ruta):
    pares = np.array([(f["fe_manual"], f["fe_predicha"]) for f in filas if f["fe_predicha"] is not None])
    media, dif = pares.mean(axis=1), pares[:, 1] - pares[:, 0]
    fig, eje = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    eje.grid(True, color=REJILLA, lw=1)
    eje.set_axisbelow(True)
    eje.scatter(media, dif, s=60, color=AZUL, edgecolor="white", lw=1.5, zorder=3)
    sesgo, limite = resumen["fe_sesgo"], 1.96 * resumen["fe_desviacion"]
    for valor, nombre in ((sesgo, "sesgo"), (sesgo + limite, "+1.96 DE"), (sesgo - limite, "−1.96 DE")):
        eje.axhline(valor, color=TINTA_2, lw=1.5, ls=(0, (6, 4)))
        eje.annotate(f"{nombre}: {valor:+.1f}".replace("-", "−"), (1, valor), xycoords=("axes fraction", "data"),
                     xytext=(-4, 4), textcoords="offset points", ha="right", color=TINTA, fontsize=9)
    eje.set_xlabel("Media de FE manual y predicha (%)", color=TINTA_2)
    eje.set_ylabel("FE predicha − manual (puntos)", color=TINTA_2)
    eje.set_title(f"Bland–Altman de la FE en {len(pares)} pacientes de prueba", color=TINTA, loc="left")
    eje.tick_params(colors=TINTA_2, length=0)
    eje.spines[["top", "right"]].set_visible(False)
    eje.spines[["left", "bottom"]].set_color(REJILLA)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def pintar(imagen, mascara):
    bajo, alto = np.percentile(imagen, (1, 99))
    rgb = np.repeat(np.clip((imagen - bajo) / (alto - bajo), 0, 1)[..., None], 3, axis=-1)
    for etiqueta, color in COLORES.items():
        zona = mascara == etiqueta
        rgb[zona] = 0.5 * rgb[zona] + 0.5 * np.array(color)
    return rgb


def figura_cortes(red, carpeta, dispositivo, ruta):
    """Tres cortes (base, medio, ápex) en diástole: imagen, manual y predicha."""
    f = datos.leer_fase(carpeta, "ED")
    pred = segmentar(red, f, dispositivo)
    con_vi = np.flatnonzero((f.mascara == metricas.VI).any(axis=(0, 1)))
    elegidos = con_vi[np.round(np.linspace(0, len(con_vi) - 1, 5)).astype(int)[1:4]]
    x, y = (int(c.mean()) for c in np.nonzero(f.mascara)[:2])
    r = round(65 / f.espaciado[0])
    zona = np.s_[max(x - r, 0):x + r, max(y - r, 0):y + r]
    fig, ejes = plt.subplots(3, 3, figsize=(7, 7.4), layout="constrained")
    for fila, k in zip(ejes, elegidos):
        imagen = f.imagen[..., k][zona]
        for eje, mascara in zip(fila, (np.zeros_like(imagen), f.mascara[..., k][zona], pred[..., k][zona])):
            eje.imshow(pintar(imagen, mascara).transpose(1, 0, 2))
            eje.axis("off")
    for eje, titulo in zip(ejes[0], ("Imagen", "Manual", "Predicha")):
        eje.set_title(titulo, color=TINTA)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORES.values()],
               ["Ventrículo derecho", "Miocardio", "Ventrículo izquierdo"], loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def entrenar(pacientes, division, salida, epocas, lote=16):
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    x, y = cortes(pacientes, division["entrenamiento"])
    xv, yv = cortes(pacientes, division["validacion"])
    print(f"{len(x)} cortes de entrenamiento, {len(xv)} de validación, en {dispositivo}", flush=True)
    red = UNet().to(dispositivo, memory_format=torch.channels_last)      # un tercio más rápido en CPU
    opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epocas * (len(x) // lote))
    mejor, historia, inicio = 0.0, [], time.time()
    for epoca in range(1, epocas + 1):
        red.train()
        orden = rng.permutation(len(x))
        for k in range(len(x) // lote):
            i = orden[k * lote:(k + 1) * lote]
            a, b = aumentar(x[i].copy(), y[i].copy(), rng)
            valor = perdida(red(torch.from_numpy(a)[:, None].to(dispositivo)), torch.from_numpy(b).to(dispositivo))
            opt.zero_grad()
            valor.backward()
            opt.step()
            plan.step()
        red.eval()
        with torch.inference_mode():
            pred = np.concatenate([red(torch.from_numpy(xv[k:k + 32])[:, None].to(dispositivo)).argmax(1).cpu().numpy()
                                   for k in range(0, len(xv), 32)])
        dices = {n: round(metricas.dice(pred, yv, e), 4) for n, e in metricas.ESTRUCTURAS.items()}
        historia.append({"epoca": epoca, **dices})
        print(historia[-1], f"{time.time() - inicio:.0f} s", flush=True)
        if np.mean(list(dices.values())) > mejor:       # la época se elige con validación, nunca con prueba
            mejor = np.mean(list(dices.values()))
            torch.save(red.state_dict(), salida / "unet.pt")
    red.load_state_dict(torch.load(salida / "unet.pt", weights_only=True))
    return red, historia, dispositivo


def main():
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--datos", required=True, type=Path)
    args.add_argument("--salida", type=Path, default=Path("results"))
    args.add_argument("--epocas", type=int, default=40)
    args = args.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    pacientes = datos.buscar_pacientes(args.datos)
    division = datos.dividir(pacientes)
    datos.guardar_division(division, args.salida / "splits.json")
    red, historia, dispositivo = entrenar(pacientes, division, args.salida, args.epocas)
    filas = evaluar(red, pacientes, division["prueba"], dispositivo)
    resumen = resumir(filas)
    (args.salida / "metricas.json").write_text(
        json.dumps({"resumen": resumen, "epocas": args.epocas, "por_paciente": filas, "historia": historia}, indent=1) + "\n")
    bland_altman(filas, resumen, args.salida / "bland_altman.png")
    figura_cortes(red, pacientes[division["prueba"][0]], dispositivo, args.salida / "cortes.png")
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
