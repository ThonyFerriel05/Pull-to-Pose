"""Revisa si la escena esta lista para pasar a UEFN con pase_uefn, que lee el .blend guardado sin este addon. Revisar no cambia nada."""
import math
import textwrap
import bpy
from bpy.app.handlers import persistent
from mathutils import Euler, Matrix, Quaternion, Vector
from . import pelea, pista
from .esqueletos import HUESOS

FPS, GIRO, ESTIRA = 30, 60, .1                              # cuadros por segundo, grados de golpe en un cuadro y centimetros
DEDOS = ("index", "middle", "ring", "pinky", "thumb")       # pase_uefn no mira los giros de estos
QUIEN = {"jugador": "tu personaje", "zangano": "el z\u00e1ngano"}


PARTE = {"pelvis": "la cadera", "spine": "la espalda", "neck": "el cuello", "head": "la cabeza", "clavicle": "el hombro", "upperarm": "el brazo", "lowerarm": "el antebrazo", "hand": "la mano",
         "thigh": "el muslo", "calf": "la pierna", "foot": "el pie", "ball": "la punta del pie", "mini": "el dedo chico", "root": "la ra\u00edz"}
FEMENINO = ("hand", "calf", "ball")


def parte(hueso):
    """mini_02_r -> el dedo chico derecho (mini_02_r)"""
    x = hueso.split("_")
    if x[0] not in PARTE:
        return hueso
    a = "a" if x[0] in FEMENINO else "o"
    return PARTE[x[0]] + {"l": " izquierd" + a, "r": " derech" + a}.get(x[-1], "")


class R:
    escena = None           # nombre de la escena revisada; None: no hay nada que mostrar
    giros = ()              # lo que se midio cuadro por cuadro la ultima vez
    viejo = False           # la animacion cambio despues de medir
    espera = False          # apretaste Revisar mientras faltaba calcular
    guardo = False          # guardaste mientras faltaba calcular: en el archivo quedo la pelea vieja


def armaduras(sc):
    return [o for o in sc.objects if o.type == "ARMATURE"]


def reconocer(o):
    """(tipo, faltan, sobran). Tipo None: no es ninguno de los dos."""
    mios = {b.name for b in o.data.bones}
    for t, h in HUESOS.items():
        if set(h) == mios:
            return t, [], []
    t = max(HUESOS, key=lambda t: len(mios & set(HUESOS[t])))
    ref = set(HUESOS[t])
    return (t, sorted(ref - mios), sorted(mios - ref)) if len(mios & ref) > len(ref) / 2 else (None, [], [])


def animado(o):
    ad = o.animation_data
    return bool(ad and (ad.action or ad.nla_tracks))


def falta_calcular(sc):
    return pista.V.obrero is not None or any(b.pendiente for b in sc.pull_to_pose_pelea)


def pasan(sc):
    """{tipo: personaje} de los que se van a pasar."""
    r = {}
    for o in armaduras(sc):
        t, faltan, sobran = reconocer(o)
        if t and not faltan and not sobran and animado(o):
            r.setdefault(t, o)
    return r


def rango(sc, quienes):
    """(grave, texto, desde, hasta) si queda animacion fuera de los cuadros de la escena, o None. Es lo unico que se pasa."""
    a, b = sc.frame_start, sc.frame_end
    bs = [x for x in sc.pull_to_pose_pelea if x.quien in quienes or x.a_quien in quienes]
    if any(x.desde < 0 for x in bs):
        return True, "Hay un agarre o golpe antes del cuadro 0. Mu\u00e9velo m\u00e1s adelante", None, None
    if bs:
        # el agarre entero: desde que la mano sale hasta que los dos vuelven
        d, h = max(0, min(x.desde for x in bs) - pelea.LLEGA), max(x.hasta for x in bs) + pelea.SUELTA
        if any(x.desde < a or x.hasta > b for x in bs):
            return True, "Un agarre o golpe queda cortado: solo pasan los cuadros %d a %d" % (a, b), min(a, d), max(b, h)
        if d < a or h > b:
            return False, "El comienzo o el final de un agarre o golpe queda cortado: pasan los cuadros %d a %d" % (a, b), min(a, d), max(b, h)
    fs = [o.animation_data.action.frame_range for o in quienes if o.animation_data.action]
    if fs:
        d, h = max(0, math.floor(min(f[0] for f in fs))), math.ceil(max(f[1] for f in fs))
        if d < a - pelea.CIERRE or h > b + pelea.CIERRE:
            return False, "Pasan solo los cuadros %d a %d. La animaci\u00f3n va del %d al %d" % (a, b, d, h), min(a, d), max(b, h)
    return None


def rapido(sc):
    """Lo que se puede mirar sin recorrer la animacion: [(grave, texto, arreglo, datos)]."""
    r, vistos = [], set()
    if falta_calcular(sc):
        r.append((True, "Falta terminar de calcular la pelea", "calcular", None))
    fps = sc.render.fps / sc.render.fps_base
    if abs(fps - FPS) > .001:
        r.append((True, "La escena va a %g cuadros por segundo y tiene que ir a 30" % round(fps, 2), "fps", None))
    for o in armaduras(sc):
        t, faltan, sobran = reconocer(o)
        if t is None:
            r.append((False, "%s no pasa: no es tu personaje ni el z\u00e1ngano" % o.name, None, None))
            continue
        if faltan or sobran:
            x = ["faltan " + ", ".join(faltan[:3])] * bool(faltan) + ["sobran " + ", ".join(sobran[:3])] * bool(sobran)
            r.append((True, "%s tiene los huesos cambiados: %s" % (o.name, "; ".join(x)), None, None))
            continue
        if t in vistos:
            r.append((True, "Hay dos veces %s en la escena. Deja uno solo" % QUIEN[t], None, None))
            continue
        vistos.add(t)
        if not animado(o):
            r.append((False, "%s no pasa: todav\u00eda no tiene animaci\u00f3n" % o.name, None, None))
        elif max(abs(v - 1) for v in o.matrix_world.to_scale()) > 1e-4:
            r.append((True, "%s tiene el tama\u00f1o cambiado (%.2f veces). Tiene que estar en 1" % (o.name, o.matrix_world.to_scale().x), None, None))
    p = pasan(sc)
    if not p:
        r.append((True, "Ning\u00fan personaje tiene animaci\u00f3n todav\u00eda", None, None))
    else:
        x = rango(sc, list(p.values()))
        if x:
            r.append((x[0], x[1], "rango" if x[2] is not None else None, x[2:]))
    return r


def _solo_claves(o):
    """Si la pose sale solo de las claves. Con restricciones, NLA o controladores no se puede medir sin mover la escena."""
    ad = o.animation_data
    return bool(ad.action and ad.action_slot) and not ad.nla_tracks and not ad.drivers and ad.action_influence == 1 and not any(p.constraints for p in o.pose.bones) and all(
        b.use_inherit_rotation and b.inherit_scale == "FULL" for b in o.data.bones)


def medir(sc):
    """Recorre las claves sin mover la escena: giros bruscos y huesos estirados. [(grave, texto, arreglo, cuadro)]"""
    r = []
    for t, o in pasan(sc).items():
        if not _solo_claves(o):
            r.append((False, "%s usa restricciones u otra animaci\u00f3n encima: no pude medir sus giros" % o.name, None, None))
            continue
        cv = {}
        for (ruta, i), f in pelea._curvas(pelea._bolsa(o.animation_data.action, o.animation_data.action_slot.identifier)).items():
            if not f.mute and ruta.startswith('pose.bones["'):
                cv.setdefault(pelea._hueso_de(ruta), {}).setdefault(ruta.rsplit(".", 1)[1], []).append((i, f))
        orden, plan = [b for b in o.data.bones if not b.parent], []
        for b in orden:                                     # crece mientras se recorre: primero los de arriba
            orden.extend(b.children)
        for b in orden:
            p, c = o.pose.bones[b.name], cv.get(b.name, {})
            canal = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(p.rotation_mode, "rotation_euler")
            v = {k: list(getattr(p, k)) for k in ("location", canal, "scale")}
            reposo = b.parent.matrix_local.inverted() @ b.matrix_local if b.parent else b.matrix_local.copy()
            plan.append((b.name, b.parent.name if b.parent else None, reposo, p.rotation_mode, canal, v, [(v[k], i, f) for k in v for i, f in c.get(k, ())]))
        peor_giro, peor_largo, ant, mal = (0, 0, ""), (0, 0, ""), {}, 0
        for t_ in range(sc.frame_start, sc.frame_end + 1):
            M, giros, salto = {}, {}, False
            for n, padre, reposo, modo, canal, v, fs in plan:
                for l, i, f in fs:
                    l[i] = f.evaluate(t_)
                g = v[canal]
                q = Quaternion(g).normalized() if modo == "QUATERNION" else Quaternion(g[1:], g[0]) if modo == "AXIS_ANGLE" else Euler(g, modo).to_quaternion()
                m = reposo @ Matrix.LocRotScale(Vector(v["location"]), q, Vector(v["scale"]))
                M[n] = m = M[padre] @ m if padre else m
                if padre and n != "pelvis":
                    d = abs((m.translation - M[padre].translation).length * 100 - HUESOS[t][n][1])
                    if d > peor_largo[0]:
                        peor_largo = d, t_, n
                if not n.startswith(DEDOS):
                    giros[n] = q = m.to_quaternion()
                    if n in ant:
                        a = math.degrees(2 * math.acos(min(1, abs(q.dot(ant[n])))))
                        salto = salto or a > GIRO
                        if a > peor_giro[0]:
                            peor_giro = a, t_, n
            mal += salto
            ant = giros
        if peor_largo[0] > ESTIRA:
            r.append((True, "%s: %s se estira %.1f cm" % (o.name, parte(peor_largo[2]), peor_largo[0]), "ver", peor_largo[1]))
        if mal:
            otros = " Hay %d cuadros as\u00ed" % mal if mal > 1 else ""
            r.append((False, "%s: %s gira %.0f\u00b0 de golpe en el cuadro %d.%s" % (o.name, parte(peor_giro[2]), peor_giro[0], peor_giro[1], otros), "ver", peor_giro[1]))
    return r


def revisar(sc):
    R.giros, R.escena, R.viejo, R.espera = medir(sc), sc.name, False, False
    pista.refrescar()


# ---------------------------------------------------------------- avisos de pista.py
def al_terminar(op, sc):
    """La pelea quedo calculada."""
    if R.guardo:
        op.report({"WARNING"}, "Guardaste antes de que terminara. Guarda otra vez con Ctrl+S")
    if R.espera or R.escena == sc.name:
        revisar(sc)


def al_cancelar():
    R.espera = False


@persistent
def _guardado(*_):
    sc = bpy.context.scene
    R.guardo = bool(sc and falta_calcular(sc))


@persistent
def _abierto(*_):
    R.escena, R.giros, R.viejo, R.espera, R.guardo = None, (), False, False, False


@persistent
def _cambio(sc, dep):
    if R.escena and not R.viejo and (dep.id_type_updated("ACTION") or dep.id_type_updated("ARMATURE")):
        R.viejo = True
        pista.refrescar()


# ---------------------------------------------------------------- botones
class POSAR_OT_uefn(bpy.types.Operator):
    """Mira si la escena est\u00e1 lista para pasar a UEFN. No cambia nada"""
    bl_idname = "posar.uefn"
    bl_label = "Revisar para UEFN"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        sc = context.scene
        revisar(sc)
        if falta_calcular(sc):                              # primero se termina la pelea, y al acabar se revisa sola
            R.espera = True
            if pista.V.obrero is None:
                bpy.ops.posar.bloque_calcular("EXEC_DEFAULT" if bpy.app.background else "INVOKE_DEFAULT")
        return {"FINISHED"}


class POSAR_OT_uefn_cerrar(bpy.types.Operator):
    """Oculta la revisi\u00f3n"""
    bl_idname = "posar.uefn_cerrar"
    bl_label = "Cerrar"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        R.escena, R.giros, R.espera = None, (), False
        return {"FINISHED"}


class POSAR_OT_uefn_rango(bpy.types.Operator):
    """Cambia el primer y el \u00faltimo cuadro de la escena para que entre todo"""
    bl_idname = "posar.uefn_rango"
    bl_label = "Incluir todo"
    bl_options = {"UNDO", "INTERNAL"}
    desde: bpy.props.IntProperty()
    hasta: bpy.props.IntProperty()

    def execute(self, context):
        context.scene.frame_start, context.scene.frame_end = self.desde, self.hasta
        revisar(context.scene)
        return {"FINISHED"}


class POSAR_OT_uefn_fps(bpy.types.Operator):
    """Pone la escena a 30 cuadros por segundo. Las claves no se mueven de cuadro, as\u00ed que la animaci\u00f3n se ve m\u00e1s r\u00e1pida o m\u00e1s lenta"""
    bl_idname = "posar.uefn_fps"
    bl_label = "Poner a 30"
    bl_options = {"UNDO", "INTERNAL"}

    def execute(self, context):
        r = context.scene.render
        r.fps, r.fps_base = FPS, 1
        for b in context.scene.pull_to_pose_pelea:          # el calculo usa el tiempo real
            b.voluntad = b.voluntad
        pista.refrescar()
        return {"FINISHED"}


class POSAR_OT_uefn_ver(bpy.types.Operator):
    """Va a ese cuadro"""
    bl_idname = "posar.uefn_ver"
    bl_label = "Ver"
    bl_options = {"INTERNAL"}
    cuadro: bpy.props.IntProperty()

    def execute(self, context):
        context.scene.frame_set(self.cuadro)
        return {"FINISHED"}


def _parrafo(c, context, texto, icono):
    ancho = max(18, int((context.region.width / context.preferences.system.ui_scale - 75) / 6.6))
    k = c.column(align=True)
    k.scale_y = .8
    for i, l in enumerate(textwrap.wrap(texto, ancho)):
        k.label(text=l, icon=icono if not i else "BLANK1")


def panel(c, context):
    sc = context.scene
    if R.guardo and not falta_calcular(sc):
        _parrafo(c, context, "Guardaste antes de que terminara el c\u00e1lculo. Guarda otra vez", "ERROR")
        c.operator_context = "INVOKE_DEFAULT"
        c.operator("wm.save_mainfile", text="Guardar", icon="FILE_TICK")
    c.operator("posar.uefn", icon="CHECKMARK")
    if R.escena != sc.name:
        return
    k = c.box().column()
    items = rapido(sc) + ([] if R.viejo else list(R.giros))
    malos = [x for x in items if x[0]]
    f = k.row()
    f.label(text="No est\u00e1 listo" if malos else "Cambi\u00f3 algo" if R.viejo else "Listo para UEFN", icon="CANCEL" if malos else "FILE_REFRESH" if R.viejo else "CHECKMARK")
    f.operator("posar.uefn_cerrar", text="", icon="X", emboss=False)
    if R.viejo:
        _parrafo(k, context, "Cambiaste la animaci\u00f3n: aprieta Revisar otra vez", "INFO")
    if not malos and not R.viejo:
        _parrafo(k, context, "Pasan %s, cuadros %d a %d" % (" y ".join(QUIEN[t] for t in pasan(sc)), sc.frame_start, sc.frame_end), "BLANK1")
    for grave, texto, arreglo, datos in malos + [x for x in items if not x[0]]:
        _parrafo(k, context, texto, "ERROR" if grave else "INFO")
        if arreglo == "calcular":
            if pista.V.obrero is None:
                k.operator("posar.bloque_calcular", icon="FILE_REFRESH")
        elif arreglo == "rango":
            o = k.operator("posar.uefn_rango", text="Usar del %d al %d" % tuple(datos))
            o.desde, o.hasta = datos
        elif arreglo == "fps":
            k.operator("posar.uefn_fps")
        elif arreglo == "ver":
            k.operator("posar.uefn_ver", text="Ir al cuadro %d" % datos).cuadro = datos
    if not malos and not R.viejo:
        if (bpy.data.is_dirty or not bpy.data.filepath) and not R.guardo:
            _parrafo(k, context, "Falta guardar: se pasa lo que est\u00e1 guardado", "ERROR")
            k.operator_context = "INVOKE_DEFAULT"
            k.operator("wm.save_mainfile", text="Guardar", icon="FILE_TICK")


CLASES = (POSAR_OT_uefn, POSAR_OT_uefn_cerrar, POSAR_OT_uefn_rango, POSAR_OT_uefn_fps, POSAR_OT_uefn_ver)
AVISOS = (("save_post", _guardado), ("load_post", _abierto), ("depsgraph_update_post", _cambio))


def register():
    for c in CLASES:
        bpy.utils.register_class(c)
    for k, f in AVISOS:
        getattr(bpy.app.handlers, k).append(f)
    pista.AL_TERMINAR, pista.AL_CANCELAR = al_terminar, al_cancelar


def unregister():
    pista.AL_TERMINAR = pista.AL_CANCELAR = None
    for k, f in AVISOS:
        if f in getattr(bpy.app.handlers, k):
            getattr(bpy.app.handlers, k).remove(f)
    _abierto()
    for c in reversed(CLASES):
        bpy.utils.unregister_class(c)
