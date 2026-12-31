"""Poses fijas: el cuadro que se jala a mano queda fijo. Los arreglos de otros cuadros se apagan antes de llegar a el,
y no se puede posar pegado a uno, porque el movimiento quedaria demasiado rapido."""
import json
import math
import bpy
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from . import puente

CLAVE = "pull_to_pose_fijas"
SUAVE = 18                      # grados por cuadro que todavia se ven suaves
HASTA = 14                      # cuadros por lado, como mucho


def _con_clave(arm):
    """Cuadros donde la cadera tiene clave: si se borro la clave, la pose ya no esta fija."""
    from . import reparto
    c = reparto.curvas(arm, ["pelvis"]).get("pelvis", {})
    return {round(k.co.x) for ejes in c.values() for f in ejes.values() for k in f.keyframe_points}


def lista(arm):
    try:
        r = json.loads(arm.get(CLAVE, "[]"))
    except (TypeError, ValueError):
        r = []
    if not r:
        return []
    hay = _con_clave(arm)
    return sorted(int(t) for t in r if t in hay)


def _guardar(arm, r):
    arm[CLAVE] = json.dumps(sorted(r))


def fijar(arm, t):
    _guardar(arm, set(lista(arm)) | {int(t)})


def soltar(arm, t):
    _guardar(arm, set(lista(arm)) - {int(t)})


def separacion():
    return bpy.context.window_manager.pull_to_pose.separacion


def pegada(arm, t):
    """La pose fija que esta demasiado cerca de t, o None. En la pose fija misma siempre se puede."""
    fs = lista(arm)
    if t in fs:
        return None
    f = min(fs, key=lambda x: abs(x - t), default=None)
    return f if f is not None and abs(f - t) < separacion() else None


def siguiente(arm, t):
    """El primer cuadro hacia adelante donde ya hay lugar."""
    fs, n = lista(arm), separacion()
    while any(abs(t - f) < n for f in fs):
        t += 1
    return t


def alcance(arm, t, vecinos, giro=0.0, crecer=True):
    """(cuadros hacia atras, hacia adelante) que acompanan. giro: cuanto se movio la parte que mas giro, en radianes.
    Cuanto mas grande el movimiento, mas cuadros. Nunca llega a otra pose fija."""
    if vecinos < 1:
        return 0, 0
    n = vecinos
    if crecer:
        n = max(n, min(HASTA, math.ceil(giro * math.pi / 2 / math.radians(SUAVE)) - 1))
    fs = [f for f in lista(arm) if f != t]
    a = max((f for f in fs if f < t), default=None)
    b = min((f for f in fs if f > t), default=None)
    return (n if a is None else min(n, t - a - 1)), (n if b is None else min(n, b - t - 1))


def muy_rapido(arm, t):
    """(cuadros que hay, cuadros que harian falta) si de la pose fija anterior a esta se mueve demasiado rapido."""
    from . import reparto, cuerpo as C, salto
    a = max((f for f in lista(arm) if f < t), default=None)
    if a is None:
        return None
    cv = reparto.curvas(arm, C.CUERPO)
    g = max((salto._angulo(salto._giros(arm, cv, h, a), salto._giros(arm, cv, h, t)) for h in cv), default=0.0)
    hacen = math.ceil(g * math.pi / 2 / math.radians(SUAVE))
    return (t - a, hacen) if hacen > 1.25 * (t - a) else None


# ---------------------------------------------------------------- botones
class POSAR_OT_ir(bpy.types.Operator):
    """Va a ese cuadro"""
    bl_idname = "posar.ir"
    bl_label = "Ir al cuadro"
    bl_options = {"INTERNAL"}
    cuadro: bpy.props.IntProperty()

    def execute(self, context):
        context.scene.frame_set(self.cuadro)
        return {"FINISHED"}


class POSAR_OT_soltar_pose(bpy.types.Operator):
    """Suelta esta pose: vuelve a acompa\u00f1ar a las de al lado. La animaci\u00f3n no cambia"""
    bl_idname = "posar.soltar_pose"
    bl_label = "Soltar esta pose"
    bl_options = {"UNDO", "INTERNAL"}
    cuadro: bpy.props.IntProperty()

    def execute(self, context):
        arm = _quien(context)
        if arm is None:
            return {"CANCELLED"}
        soltar(arm, self.cuadro)
        _redibujar()
        return {"FINISHED"}


class POSAR_OT_fija_clic(bpy.types.Operator):
    """Clic en el rombo de una pose fija: la suelta"""
    bl_idname = "posar.fija_clic"
    bl_label = "Soltar pose fija"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "DOPESHEET_EDITOR" and context.region is not None and context.region.type == "WINDOW"

    def invoke(self, context, event):
        arm, s = _quien(context), context.preferences.system.ui_scale
        if arm is None or abs(event.mouse_region_y - _alto(context.region, s)) > 9 * s:
            return {"PASS_THROUGH"}
        for f in lista(arm):
            if abs(context.region.view2d.view_to_region(f, 0, clip=False)[0] - event.mouse_region_x) < 8 * s:
                soltar(arm, f)
                self.report({"INFO"}, "La pose del %d ya no est\u00e1 fija. Con Ctrl+Z vuelve" % f)
                _redibujar()
                return {"FINISHED"}
        return {"PASS_THROUGH"}


def _quien(context):
    from . import personaje, buscar_esqueleto
    arm = personaje() or buscar_esqueleto(context)
    return arm if arm and not puente.huesos_que_faltan(arm) else None


def _redibujar():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type in ("VIEW_3D", "DOPESHEET_EDITOR"):
                a.tag_redraw()


# ---------------------------------------------------------------- lo que se ve
def _alto(region, s):
    return region.height - 34 * s


def dibujar():
    context = bpy.context
    if context.area is None or context.area.type != "DOPESHEET_EDITOR":
        return
    arm = _quien(context)
    fs = lista(arm) if arm else []
    if not fs:
        return
    region, s = context.region, context.preferences.system.ui_scale
    y, r, t = _alto(region, s), 7 * s, context.scene.frame_current
    gpu.state.blend_set("ALPHA")
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")

    def forma(puntos, color):
        sh.bind()
        sh.uniform_float("color", color)
        batch_for_shader(sh, "TRIS", {"pos": puntos}, indices=[(0, 1, 2), (0, 2, 3)]).draw(sh)
    x = lambda f: region.view2d.view_to_region(f, 0, clip=False)[0]
    f = pegada(arm, t)
    if f is not None:                                   # la zona donde no se puede posar
        n = separacion() - 1
        forma([(x(f - n - .5), y - r), (x(f + n + .5), y - r), (x(f + n + .5), y + r), (x(f - n - .5), y + r)], (1, .45, .15, .25))
    for f in fs:
        forma([(x(f) - r - 1.5 * s, y), (x(f), y - r - 1.5 * s), (x(f) + r + 1.5 * s, y), (x(f), y + r + 1.5 * s)], (0, 0, 0, .9))
        forma([(x(f) - r, y), (x(f), y - r), (x(f) + r, y), (x(f), y + r)], (.35, 1, .5, 1) if f == t else (.3, .8, 1, 1))
    gpu.state.blend_set("NONE")


def _coma(x):
    return ("%.1f" % x).replace(".", ",")


def tiempo(sc):
    fps = sc.render.fps / sc.render.fps_base
    return "%s s de %s s. %g cuadros = 1 s" % (_coma((sc.frame_current - sc.frame_start) / fps), _coma((sc.frame_end - sc.frame_start + 1) / fps), round(fps, 2))


def panel(c, context, arm):
    """Avisa si el cuadro esta pegado a una pose fija, y lleva a donde si se puede."""
    sc = context.scene
    c.label(text=tiempo(sc), icon="TIME")
    if arm is None or puente.huesos_que_faltan(arm) or context.screen.is_animation_playing:
        return
    t = sc.frame_current
    f = pegada(arm, t)
    if f is not None:
        k = c.box().column(align=True)
        k.label(text="Muy pegado a tu pose del %d" % f, icon="ERROR")
        s = siguiente(arm, t)
        fila = k.row(align=True)
        fila.scale_y = 1.4
        fila.operator("posar.ir", text="Ir al %d" % s, icon="FORWARD").cuadro = s
        fila.operator("posar.ir", text="Editar el %d" % f).cuadro = f
    elif t in lista(arm):
        fila = c.row()
        fila.label(text="Pose fija", icon="KEYTYPE_KEYFRAME_VEC")
        fila.operator("posar.soltar_pose", text="Soltar").cuadro = t


CLASES = (POSAR_OT_ir, POSAR_OT_soltar_pose, POSAR_OT_fija_clic)
TECLAS, DIBUJOS = [], []


def register():
    for c in CLASES:
        bpy.utils.register_class(c)
    if not bpy.app.background:
        DIBUJOS.append(bpy.types.SpaceDopeSheetEditor.draw_handler_add(dibujar, (), "WINDOW", "POST_PIXEL"))
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name="Dopesheet", space_type="DOPESHEET_EDITOR")
        TECLAS.append((km, km.keymap_items.new("posar.fija_clic", "LEFTMOUSE", "PRESS", head=True)))


def unregister():
    for d in DIBUJOS:
        bpy.types.SpaceDopeSheetEditor.draw_handler_remove(d, "WINDOW")
    DIBUJOS.clear()
    for km, k in TECLAS:
        km.keymap_items.remove(k)
    TECLAS.clear()
    for c in reversed(CLASES):
        bpy.utils.unregister_class(c)
