"""Saltos de un solo cuadro: una parte que en un cuadro quedo en otro lado y al siguiente vuelve. Se arregla haciendo que los vecinos acompanen."""
import math
from types import SimpleNamespace
import bpy
import numpy as np
from mathutils import Quaternion
from . import cuerpo as C, puente, reparto

GRADOS = 22                     # menos que esto no se nota como salto
HASTA = 14                      # cuadros por lado, como mucho


def _angulo(a, b):
    return 2 * math.acos(min(1.0, abs(a.dot(b))))


def _giros(arm, cv, h, t):
    p, c = arm.pose.bones[h], cv.get(h, {})
    v = {}
    for canal in reparto.CANALES:
        x = list(getattr(p, canal))
        for i, f in c.get(canal, {}).items():
            x[i] = f.evaluate(t)
        v[canal] = x
    return puente.giro_en(p, v).normalized()


def buscar(arm, t, cv=None):
    """{hueso: grados} de lo que salta justo en el cuadro t: se va y vuelve. Un golpe rapido no cuenta, porque sigue de largo."""
    cv = reparto.curvas(arm, C.CUERPO) if cv is None else cv
    r = {}
    for h in cv:
        a, b, c = (_giros(arm, cv, h, x) for x in (t - 1, t, t + 1))
        ida, vuelta, queda = _angulo(a, b), _angulo(b, c), _angulo(a, c)
        if min(ida, vuelta) > math.radians(GRADOS) and queda < .5 * min(ida, vuelta):
            r[h] = math.degrees(min(ida, vuelta))
    return r


def cerca(arm, t):
    """(cuadro, huesos) del salto que se ve parado en t: el de este cuadro, o el de al lado."""
    cv = reparto.curvas(arm, C.CUERPO)
    for x in (t, t + 1, t - 1):
        r = buscar(arm, x, cv)
        if r:
            return x, r
    return None


def suavizar(arm, t, huesos, vecinos, fijos):
    """La pose del cuadro t queda como esta y los cuadros de al lado la acompanan. t tiene que ser el cuadro actual."""
    e, cv = puente.esqueleto(arm), reparto.curvas(arm, C.CUERPO)
    t1, B1 = puente.leer(arm, e)
    B0 = B1.copy()
    grande = 0.0
    for h in huesos:
        a, b, c = (_giros(arm, cv, h, x) for x in (t - 1, t, t + 1))
        d = a.slerp(c if a.dot(c) >= 0 else -c, .5).rotation_difference(b)       # lo que se aparto de sus vecinos
        j = e.id[h]
        B0[j] = B1[j] @ np.array((b.inverted() @ (a.slerp(c if a.dot(c) >= 0 else -c, .5))).to_matrix())
        grande = max(grande, min(d.angle, 2 * math.pi - d.angle))
    n = min(HASTA, max(vecinos, math.ceil(grande * math.pi / 2 / math.radians(18)) - 1))     # mas grande el salto, mas cuadros para llegar
    antes = reparto.preparar(arm, C.CUERPO, t, n)
    a = SimpleNamespace(e=e, s=SimpleNamespace(t0=t1, B0=B0), t=t1, B=B1, fijos=fijos)
    puente.clavar(arm, t)
    reparto.repartir_cuerpo(arm, a, antes, t, n)
    return n


class POSAR_OT_suavizar(bpy.types.Operator):
    """En un cuadro una parte qued\u00f3 en otro lado y se ve un salto. Deja esa pose como est\u00e1 y hace que los cuadros de al lado la acompa\u00f1en"""
    bl_idname = "posar.suavizar"
    bl_label = "Quitar el salto"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        from . import pista
        return pista.V.avance is None

    def execute(self, context):
        from . import personaje, buscar_esqueleto, refrescar
        arm = personaje() or buscar_esqueleto(context)
        x = cerca(arm, context.scene.frame_current) if arm and not puente.huesos_que_faltan(arm) else None
        if x is None:
            self.report({"INFO"}, "Aqu\u00ed no hay ning\u00fan salto")
            return {"CANCELLED"}
        t, hs = x
        bpy.ops.ed.undo_push(message="Antes de quitar el salto")
        arm = bpy.data.objects[arm.name]
        context.scene.frame_set(t)
        pies = [m for m in ("foot_l", "foot_r") if not any(h.endswith(m[-2:]) and h[:-2] in ("thigh", "calf", "foot") for h in hs) and "pelvis" not in hs]
        n = suavizar(arm, t, hs, max(1, context.window_manager.pull_to_pose.vecinos), pies)
        context.scene.frame_set(t)
        refrescar()
        self.report({"INFO"}, "Listo: del cuadro %d al %d ahora acompa\u00f1an al %d" % (t - n, t + n, t))
        return {"FINISHED"}


def panel(c, context, arm):
    from . import uefn
    if arm is None or context.screen.is_animation_playing or puente.huesos_que_faltan(arm):
        return
    x = cerca(arm, context.scene.frame_current)
    if x is None:
        return
    t, hs = x
    k = c.column(align=True)
    k.alert = True
    k.label(text="Salto en el %d: %s" % (t, uefn.parte(max(hs, key=hs.get))), icon="ERROR")
    k.operator("posar.suavizar", icon="SMOOTHCURVE")
