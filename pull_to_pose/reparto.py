"""Reparte un arreglo en los cuadros vecinos, para que no se note un salto.

Solo cambia claves que ya existen dentro del tramo. En cada una se aplica la misma
correccion, cada vez mas suave al alejarse, y lo que estaba fijo se queda donde estaba
en ESE cuadro (asi los pies no patinan).
"""
import math
import numpy as np
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from mathutils import Quaternion
from . import cuerpo as C, puente
from .arrastre import quieto

CANALES = ("rotation_quaternion", "rotation_euler", "rotation_axis_angle", "location")


def curvas(arm, huesos):
    """{hueso: {canal: {indice: curva}}} de la animacion actual."""
    ad = arm.animation_data
    if not ad or not ad.action or not ad.action_slot:
        return {}
    bolsa = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    if bolsa is None:
        return {}
    buscar = {'pose.bones["%s"].%s' % (h, c): (h, c) for h in huesos for c in CANALES}
    r = {}
    for f in bolsa.fcurves:
        k = buscar.get(f.data_path)
        if k:
            r.setdefault(k[0], {}).setdefault(k[1], {})[f.array_index] = f
    return r


def lado(distancia, vecinos):
    """vecinos: un numero, o (hacia atras, hacia adelante)."""
    return vecinos if not isinstance(vecinos, tuple) else vecinos[0] if distancia < 0 else vecinos[1]


def peso(distancia, vecinos):
    vecinos = lado(distancia, vecinos)
    return .5 + .5 * math.cos(math.pi * min(1.0, abs(distancia) / (vecinos + 1)))


def cuadros(cv, cuadro, vecinos):
    """Cuadros con clave dentro del tramo, sin contar el actual."""
    r = set()
    for canales in cv.values():
        for ejes in canales.values():
            for f in ejes.values():
                for k in f.keyframe_points:
                    d = k.co.x - cuadro
                    if .01 < abs(d) < lado(d, vecinos) + .99:
                        r.add(round(k.co.x, 3))
    return sorted(r)


def valores(arm, cv, huesos, t):
    """Canales guardados de cada hueso en el cuadro t, sin mover la linea de tiempo."""
    r = {}
    for h in huesos:
        p, c = arm.pose.bones[h], cv.get(h, {})
        r[h] = {}
        for canal in CANALES:
            v = list(getattr(p, canal))
            for i, f in c.get(canal, {}).items():
                v[i] = f.evaluate(t)
            r[h][canal] = v
    return r


def poner(arm, v):
    for h, c in v.items():
        for canal, x in c.items():
            setattr(arm.pose.bones[h], canal, x)


def preparar(arm, huesos, cuadro, vecinos):
    """Se llama ANTES de guardar la clave nueva: anota como estaban los vecinos."""
    if (max(vecinos) if isinstance(vecinos, tuple) else vecinos) < 1:
        return None
    cv = curvas(arm, huesos)
    arriba = puente.ancestros(arm) if "pelvis" in huesos else []
    ca = curvas(arm, arriba)
    return {t: valores(arm, cv, huesos, t) | valores(arm, ca, arriba, t) for t in cuadros(cv, cuadro, vecinos)}


def repartir_cuerpo(arm, a, antes, cuadro, vecinos):
    """a: el arrastre terminado. antes: lo que devolvio preparar()."""
    if not antes:
        return 0
    e, s = a.e, a.s
    actual = valores(arm, {}, e.nombres, cuadro)
    giro = C.log_rot(np.swapaxes(s.B0, 1, 2) @ a.B)             # la correccion, hueso por hueso
    corrido = a.t - s.t0
    for t, v in antes.items():
        w = peso(t - cuadro, vecinos)
        D = puente.raiz(arm, v)
        poner(arm, {h: x for h, x in v.items() if h in e.id})
        t0, B0 = puente.leer(arm, e, D)
        sol = C.Solucion(e, t0, B0)
        R0, H0 = sol.R0, sol.H0
        sol = C.Solucion(e, t0 + corrido * w, B0 @ C.exp_rot(giro * w))
        if a.fijos:
            o = C.Objetivo()
            for m in a.fijos:
                quieto(o, m, e.id[m], R0, H0)
            sol.mirada = 0.0
            for _ in range(4):
                if sol.resolver(o, 12, tol=5e-4):
                    break
        loc, propios = puente.desarmar(e, sol.t, sol.B, D)
        qs = C.mat_quat(propios)
        for j, h in enumerate(e.nombres):
            p = arm.pose.bones[h]
            puente.poner_giro(p, Quaternion(qs[j]))
            puente.clave_giro(p, t)
        pv = arm.pose.bones["pelvis"]
        pv.location = loc
        pv.keyframe_insert("location", frame=t, group="pelvis")
    poner(arm, actual)
    return len(antes)


def repartir_giros(arm, giros, antes, cuadro, vecinos):
    """Para los dedos: cada vecino se acerca a la forma elegida, sin pasarse nunca de ella."""
    if not antes:
        return 0
    huesos = list(giros)
    actual = valores(arm, {}, huesos, cuadro)
    for t, v in antes.items():
        w = peso(t - cuadro, vecinos)
        poner(arm, v)
        for h in huesos:
            p = arm.pose.bones[h]
            puente.poner_giro(p, puente.quat_de(p).slerp(giros[h], w))
            puente.clave_giro(p, t)
    poner(arm, actual)
    return len(antes)
