"""Peso: hace que el cuerpo se mueva como una masa.

Mira como acelera la animacion que ya hay y calcula lo que harian un torso, una cabeza y unos brazos con peso:
se atrasan al arrancar, se pasan un poco al frenar y despues se acomodan. La cadera cede sobre las piernas.
Lo que esta apoyado (pies en el piso, manos que tocan al otro) no se mueve de su lugar.
"""
import math
import numpy as np
from mathutils import Quaternion
from . import cuerpo as C, puente, reparto, agarre
from .arrastre import quieto

# hueso: (cuanto le afecta, vueltas por segundo con que se acomoda, cuanto se frena, tope en radianes)
MASAS = {"spine_01": (.22, 2.4, .55, .12), "spine_02": (.22, 2.4, .55, .12), "spine_03": (.24, 2.3, .52, .13), "spine_04": (.24, 2.3, .52, .13),
         "spine_05": (.24, 2.2, .50, .13), "neck_01": (.30, 2.6, .45, .16), "neck_02": (.30, 2.6, .45, .16), "head": (.40, 2.8, .42, .24)}
for _s in C.LADOS:
    MASAS.update({"clavicle_" + _s: (.18, 2.6, .55, .10), "upperarm_" + _s: (.42, 1.9, .45, .38), "hand_" + _s: (.55, 3.2, .40, .45)})
CADERA = (.30, 2.3, .55, .07)       # cuanto, vueltas por segundo, freno, tope en metros
ANTES = 8                           # cuadros que mira antes del tramo, para llegar ya en movimiento


def _resorte(empuje, w, z, tope, dt):
    """Una masa colgada de un resorte: empuje [cuadros, 3] -> desplazamiento [cuadros, 3]."""
    x, v, r, n = np.zeros(3), np.zeros(3), np.zeros_like(empuje), 6
    h = dt / n
    for i in range(1, len(empuje)):
        for k in range(n):
            f = empuje[i - 1] + (empuje[i] - empuje[i - 1]) * (k + .5) / n
            v = v + h * (f - w * w * x - 2 * z * w * v)
            x = x + h * v
        m = float(np.linalg.norm(x))
        r[i] = x * (tope * math.tanh(m / tope) / m) if m > 1e-9 else x     # tope blando
    return r


def _suave(X, sigma=.8):
    n = int(3 * sigma) + 1
    k = np.exp(-np.arange(-n, n + 1) ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    P = np.concatenate([np.repeat(X[:1], n, 0), X, np.repeat(X[-1:], n, 0)])
    return np.stack([np.convolve(P[:, c], k, "valid") for c in range(X.shape[1])], 1)


def dar_peso(arm, ini, fin, fuerza=1.0, fps=30.0, otro=None, fijos=(), avisar=None):
    """Agrega peso a la animacion entre ini y fin. Devuelve cuantos cuadros cambio."""
    e = puente.esqueleto(arm)
    arriba, huesos = puente.ancestros(arm), list(C.CUERPO)
    cv, ca = reparto.curvas(arm, huesos), reparto.curvas(arm, arriba)
    ahora = reparto.valores(arm, {}, huesos, 0)
    ts = list(range(ini - ANTES, fin + 2))
    base = {}
    for t in ts:
        D = puente.raiz(arm, reparto.valores(arm, ca, arriba, t))
        reparto.poner(arm, reparto.valores(arm, cv, huesos, t))
        t0, B0 = puente.leer(arm, e, D)
        base[t] = (t0, B0, D, *e.fk(t0, B0))
    reparto.poner(arm, ahora)
    dt, H, R = 1.0 / fps, np.array([base[t][4] for t in ts]), np.array([base[t][3] for t in ts])
    M = np.array(arm.matrix_world)[:3, :3]              # si el objeto esta girado, da igual: todo se mide en su espacio
    escala = float(np.cbrt(abs(np.linalg.det(M))))
    def acel(X):
        X = _suave(X)
        a = np.zeros_like(X)
        a[1:-1] = (X[2:] - 2 * X[1:-1] + X[:-2]) / dt ** 2
        a[0], a[-1] = a[1], a[-2]
        x = np.linalg.norm(a, axis=1, keepdims=True) * escala
        return a * np.minimum(1.0, 60.0 / np.maximum(x, 1e-9))      # un corte brusco no lanza el cuerpo
    # centro de masa de lo que cuelga de cada hueso
    centro = H + np.einsum("tnij,nj->tni", R, e.cm_loc)
    cuelga = np.zeros((e.n, e.n))
    for i in range(e.n):
        k = i
        while k >= 0:
            cuelga[k, i] = e.masa[i]
            k = e.padre[k] if k else -1
    vueltas = {}
    for b, (cuanto, hz, freno, tope) in MASAS.items():
        j = e.id[b]
        cm = np.einsum("i,tij->tj", cuelga[j] / max(cuelga[j].sum(), 1e-9), centro)
        L = cm - H[:, j]
        a = acel(H[:, j])
        empuje = -np.cross(L, a) / np.maximum((L * L).sum(1), (.12 * e.talla) ** 2)[:, None]
        vueltas[j] = _resorte(empuje * cuanto * fuerza, 2 * math.pi * hz, freno, tope * min(1.6, max(.3, fuerza)), dt)
    cuanto, hz, freno, tope = CADERA
    cadera = _resorte(-acel(H[:, 0]) * cuanto * fuerza, 2 * math.pi * hz, freno, tope * e.talla * min(1.6, max(.3, fuerza)), dt)
    # que esta apoyado en cada cuadro
    pies = {}
    for b in ("foot_l", "foot_r"):
        j = e.id[b]
        v = np.linalg.norm(np.gradient(H[:, j], axis=0), axis=1)
        bajo = H[:, j, 2] < np.percentile(H[:, [e.id["foot_l"], e.id["foot_r"]], 2], 5) + .06 * e.talla
        pies[b] = np.clip(1 - (v / e.talla - .010) / .025, 0, 1) * bajo
    manos = {}
    if otro is not None:
        Rz = agarre.piel_de(otro)
        co = reparto.curvas(otro, Rz.nombres)
        ms = [agarre.Mano(arm, l) for l in C.LADOS]
        for m in ms:
            manos[m.hueso] = np.zeros(len(ts))
        for i, t in enumerate(ts):
            campo = agarre.Campo(arm, otro, agarre.choque._base(otro, Rz, reparto.valores(otro, co, Rz.nombres, t)))
            for m in ms:
                j = e.id[m.hueso]
                s, _n = campo.cerca(H[i, j], m.radio).mide(m.palma @ R[i, j].T + H[i, j])
                manos[m.hueso][i] = min(1.0, max(0.0, 1 - (float(s.min()) - .02) / .04))
    suyas = agarre.anotar_manos(otro, arm, list(range(ini, fin + 1))) if otro is not None else {}
    listos = {}
    pesos = agarre.pesos_del_tramo(arm, "lr", list(range(ini, fin + 1)))
    for i, t in enumerate(ts):
        w = pesos.get(t, 0.0)
        if w < 1e-3:
            continue
        t0, B0, D, R0, H0 = base[t]
        giro = np.zeros((e.n, 3))
        for j, x in vueltas.items():
            giro[j] = R0[j].T @ x[i] * w
        for b, x in manos.items():                      # el brazo que agarra no se suelta para balancearse
            for h in ("clavicle_", "upperarm_", "hand_"):
                giro[e.id[h + b[-1]]] *= 1 - x[i]
        sol = C.Solucion(e, t0, B0)
        sol = C.Solucion(e, t0 + cadera[i] * w, B0 @ C.exp_rot(giro))
        o, algo = C.Objetivo(), False
        for b, x in list(pies.items()) + list(manos.items()):
            f = 1.0 if b in fijos else float(x[i])
            if f > .02:
                j, algo = e.id[b], True
                meta = sol.H0[j] + (H0[j] - sol.H0[j]) * f
                Rm = C.exp_rot((C.log_rot((R0[j] @ sol.R0[j].T)[None])[0] * f)[None])[0] @ sol.R0[j]
                o.punto(j, (0, 0, 0), meta, C.PESO_FIJO).giro(j, Rm, 60.0)
        for b in fijos:
            if b not in pies and b not in manos:
                quieto(o, b, e.id[b], R0, H0)
                algo = True
        if algo:
            sol.mirada = 0.0
            for _ in range(3):
                if sol.resolver(o, 10, tol=5e-4):
                    break
        listos[t] = (sol, D)
        if avisar:
            avisar()
    for t, (sol, D) in listos.items():
        reparto.poner(arm, reparto.valores(arm, cv, huesos, t))
        loc, propios = puente.desarmar(e, sol.t, sol.B, D)
        qs = C.mat_quat(propios)
        for j, n in enumerate(e.nombres):
            puente.poner_giro(arm.pose.bones[n], Quaternion(qs[j]))
            puente.clave_giro(arm.pose.bones[n], t)
        arm.pose.bones["pelvis"].location = loc
        arm.pose.bones["pelvis"].keyframe_insert("location", frame=t, group="pelvis")
    reparto.poner(arm, ahora)
    agarre.seguir_manos(otro, arm, suyas)           # las manos del otro que lo tenian agarrado van con el
    return len(listos)
