"""Modelo chico entrenado con movimientos reales: propone como acompana el resto del cuerpo.

Datos: mocap.cs.cmu.edu (base creada con fondos de NSF EIA-0196217).
Solo numpy. Propone una DIFERENCIA respecto a la pose de partida; el calculo de
cuerpo entero la usa como guia y es quien llega exacto al punto.
"""
import os
import numpy as np
from . import cuerpo as C

CLAVE = (("hand_l", .7), ("hand_r", .7), ("foot_l", 0), ("foot_r", 0), ("pelvis", 0), ("spine_05", .3), ("head", .5),
         ("lowerarm_l", 0), ("lowerarm_r", 0), ("calf_l", 0), ("calf_r", 0))
MAXIMO = 1.0


def marco(R):
    """Ejes parados sobre el piso, mirando hacia donde mira la cadera."""
    x = R[:, 0, :, 0].copy()
    x[:, 2] = 0
    n = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.where(n < 1e-3, np.array([1.0, 0, 0]), x / np.maximum(n, 1e-3))
    z = np.zeros_like(x); z[:, 2] = 1
    return np.stack([x, C.cruz(z, x), z], 2)


def claves(e, R, H):
    return np.stack([H[:, e.id[b]] + R[:, e.id[b], :, 1] * (f * e.largo[e.id[b]]) for b, f in CLAVE], 1) / e.talla


def entrada(e, R, H, B, mov, hay):
    """mov [n,11,3] en el esqueleto (ya dividido por la talla), hay [n,11]."""
    n = len(B)
    F = marco(R)
    K = claves(e, R, H) - H[:, None, 0] / e.talla
    m = mov * hay[..., None]
    return np.concatenate([(np.swapaxes(F, 1, 2) @ R[:, 0])[:, :, :2].reshape(n, -1), B[:, 1:, :, :2].reshape(n, -1),
                           H[:, 0, 2:] / e.talla, (K @ F).reshape(n, -1), (m @ F).reshape(n, -1) * 3, hay], 1), F


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -30, 30)))


class Natural:
    def __init__(self, ruta=None, fuerza=1.0):
        z = np.load(ruta or os.path.join(os.path.dirname(os.path.abspath(__file__)), "natural.npz"))
        self.p = {k: z[k].astype(np.float32) for k in z.files}
        self.fuerza = fuerza

    def red(self, x):
        p = self.p
        h = ((x - p["mx"]) / p["sx"]).astype(np.float32)
        i = 0
        while "W%d" % (i + 1) in p:
            h = silu(h @ p["W%d" % i] + p["b%d" % i]); i += 1
        return (h @ p["W%d" % i] + p["b%d" % i]) * p["sy"]

    @staticmethod
    def punto_clave(e, hueso, local):
        """Punto de control mas parecido a la parte agarrada."""
        t = hueso[:-2] if hueso[-2:] in ("_l", "_r") else hueso
        s, lejos = hueso[-2:], local[1] > .5 * e.largo[e.id[hueso]]
        q = {"upperarm": "lowerarm" + s if local[1] > .05 * e.largo[e.id[hueso]] else "spine_05", "lowerarm": ("hand" if lejos else "lowerarm") + s, "thigh": "calf" + s,
             "calf": ("foot" if lejos else "calf") + s, "spine_01": "pelvis", "spine_02": "pelvis", "spine_03": "spine_05",
             "spine_04": "spine_05", "clavicle": "spine_05", "neck_01": "head", "neck_02": "head"}.get(t, hueso)
        return [c[0] for c in CLAVE].index(q)

    def proponer(self, a):
        if a.girar:
            return
        e, s = a.e, a.s
        if not hasattr(a, "nat"):
            hay = np.zeros((1, 11))
            k = self.punto_clave(e, a.hueso, a.local)
            for b in [m for m in a.fijos if m[:4] in ("hand", "foot")] + [CLAVE[k][0]]:       # asi se entreno
                hay[0, [c[0] for c in CLAVE].index(b)] = 1
            x, F = entrada(e, s.R0[None], s.H0[None], s.B0[None], np.zeros((1, 11, 3)), hay)
            a.nat = (x, F[0], 138 + 1 + 33 + 3 * k, self.red(x)[0])
        x, F, col, y0 = a.nat
        d = (a.destino - a.p0) / e.talla
        n = np.linalg.norm(d)
        x = x.copy()
        x[0, col:col + 3] = (d * min(1, MAXIMO / max(n, 1e-9))) @ F * 3
        aplicar(e, s, (self.red(x)[0] - y0) * self.fuerza, F)


def aplicar(e, s, y, F):
    """Pone la propuesta como pose de referencia del calculo."""
    v = np.clip(y[:3 * e.n].reshape(e.n, 3).astype(float), -1.6, 1.6)
    s.anc_B = s.B0 @ C.exp_rot(v)
    s.anc_t = s.t0 + F @ y[3 * e.n:].astype(float) * e.talla
    for j in e.bis:
        lo, hi = s.blim[j]
        s.anc_ang[j] = min(max(float(v[j] @ e.eje[j]), lo - s.ang0[j]), hi - s.ang0[j])
