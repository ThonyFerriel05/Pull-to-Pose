"""Formas de mano: puno, abierta y relajada. Se calculan con las medidas de cada esqueleto."""
import math
import numpy as np
from mathutils import Matrix, Quaternion, Vector

LARGOS = ("index", "middle", "ring", "pinky")
# doblez total de cada articulacion respecto a un dedo recto, en grados; y abanico de cada dedo
FORMAS = {
    "PUNO": {"doblez": ((86, 104, 66), (89, 106, 66), (91, 106, 66), (92, 104, 64)), "abanico": (0, 0, 0, 0)},
    "ABIERTA": {"doblez": ((2, 4, 3), (0, 4, 3), (2, 4, 3), (6, 5, 4)), "abanico": (7, 1, -5, -12)},
    "RELAJADA": {"doblez": ((18, 26, 14), (24, 30, 16), (30, 34, 18), (34, 36, 18)), "abanico": (2, 0, -2, -4)},
}


def nombres(lado):
    return ["%s_%s_%s" % (d, k, lado) for d in LARGOS for k in ("metacarpal", "01", "02", "03")] + ["thumb_0%d_%s" % (i, lado) for i in (1, 2, 3)]


def _dir(b):
    return (b.tail_local - b.head_local).normalized()


def _gira(eje, grados):
    return Quaternion(eje, math.radians(grados))


def calcular(arm, lado, forma):
    """{hueso: giro local} para la forma pedida, partiendo de la mano en reposo."""
    bs = arm.data.bones
    f = FORMAS[forma]
    mano = bs["hand_" + lado]
    nud = [bs[d + "_01_" + lado].head_local for d in LARGOS]
    largo = (nud[1] - mano.head_local).normalized()                     # de la muneca a los nudillos
    ancho = (nud[3] - nud[0])
    ancho = (ancho - ancho.dot(largo) * largo).normalized()             # del indice al menique
    palma = largo.cross(ancho).normalized()
    if palma.dot(_dir(bs["middle_02_" + lado])) < 0:                    # hacia donde se cierran los dedos
        palma.negate()
    cierra = largo.cross(palma).normalized()                            # girar en + cierra el dedo
    mundo, res = {}, {}

    def poner(n, dir_nueva, arriba=None):
        """Lleva el hueso a una direccion con el giro mas corto desde donde lo deja su padre."""
        b = bs[n]
        gp = mundo.get(b.parent.name, Quaternion())
        q = (gp @ _dir(b)).rotation_difference(dir_nueva)
        g = q @ gp
        mundo[n] = g
        r0 = b.matrix_local.to_quaternion()
        res[n] = r0.inverted() @ (gp.inverted() @ g) @ r0

    punta = {}
    for i, d in enumerate(LARGOS):
        res[d + "_metacarpal_" + lado] = Quaternion()
        mundo[d + "_metacarpal_" + lado] = Quaternion()
        base = _gira(palma, f["abanico"][i] * (1 if palma.cross(largo).dot(ancho) < 0 else -1)) @ largo
        eje = _gira(palma, f["abanico"][i] * (1 if palma.cross(largo).dot(ancho) < 0 else -1)) @ cierra
        p, ang = nud[i].copy(), 0
        punta[d] = [p.copy()]
        for k in range(3):
            n = "%s_0%d_%s" % (d, k + 1, lado)
            ang += f["doblez"][i][k]
            v = _gira(eje, ang) @ base
            poner(n, v)
            p = p + v * bs[n].length
            punta[d].append(p.copy())
    # pulgar: por donde pasa cada articulacion
    t = [bs["thumb_0%d_%s" % (i, lado)] for i in (1, 2, 3)]
    p = t[0].head_local.copy()
    if forma == "PUNO":
        g = .021                                                        # grosor de dedo: el pulgar va por fuera
        meta = [punta["index"][2] + palma * g * .80 - ancho * .008 - largo * .012,
                punta["index"][2] + palma * g * .95 - largo * .004 + ancho * .012,
                punta["middle"][2] + palma * g * .85 + largo * .002 + ancho * .010]
    elif forma == "ABIERTA":
        v = (-ancho * .80 + largo * .55 + palma * .22).normalized()
        meta = [p + v * .06, p + v * .1, p + v * .14]
    else:
        v = (-ancho * .38 + largo * .80 + palma * .46).normalized()
        w = (-ancho * .10 + largo * .93 + palma * .35).normalized()
        meta = [p + v * .06, p + v * .06 + w * .03, p + v * .06 + w * .07]
    for b, m in zip(t, meta):
        v = (m - p).normalized()
        poner(b.name, v)
        p = p + v * b.length
    return res
