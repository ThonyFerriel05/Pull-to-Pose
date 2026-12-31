"""La pista de pelea: los bloques, sus botones y el dibujo debajo de la linea de tiempo."""
import bpy
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from . import pelea, puente

ALTO, BORDE = 22, 7                     # pixeles: alto de un bloque y ancho de la punta que se estira
PISO, PISO_MARCAS = 22, 46              # donde empieza la pista; con marcadores va mas arriba, para no taparlos
COLOR = {"AGARRA": (.18, .62, .34)}
DIBUJOS = []
TECLAS = []


class V:
    sobre = None            # (indice, "medio" | "ini" | "fin") bajo el mouse
    moviendo = None         # indice del bloque que se esta moviendo


def _pendiente(self, context):
    self.pendiente = True
    refrescar()


def _solo_dibujar(self, context):
    refrescar()


def _es_personaje(self, o):
    return o.type == "ARMATURE" and not puente.huesos_que_faltan(o)


class Bloque(bpy.types.PropertyGroup):
    tipo: bpy.props.EnumProperty(name="Tipo", items=(("AGARRA", "Agarra", "Una mano agarra al otro y no lo suelta hasta el final del bloque"),))
    quien: bpy.props.PointerProperty(type=bpy.types.Object, name="Quien agarra", poll=_es_personaje, update=_pendiente)
    a_quien: bpy.props.PointerProperty(type=bpy.types.Object, name="A quien", poll=_es_personaje, update=_pendiente)
    zona: bpy.props.EnumProperty(name="Zona", items=(("CUELLO", "Cuello", "La mano rodea el cuello"),), update=_pendiente)
    mano: bpy.props.EnumProperty(name="Mano", default="CERCA", update=_pendiente, items=(
        ("CERCA", "La m\u00e1s cercana", "El addon elige la mano que le queda mejor"), ("DER", "Derecha", ""), ("IZQ", "Izquierda", "")))
    desde: bpy.props.IntProperty(name="Agarra en", description="Cuadro en que la mano llega", update=_pendiente)
    hasta: bpy.props.IntProperty(name="Suelta en", description="Cuadro en que la mano suelta", update=_pendiente)
    voluntad: bpy.props.IntProperty(
        name="Resistencia", default=80, min=0, max=100, subtype="PERCENTAGE", update=_pendiente,
        description="Cuanto se resiste el otro. En 0 cuelga sin fuerza; desde 30 lleva una mano al brazo que lo agarra, y desde 60 las dos")
    jala: bpy.props.IntProperty(
        name="Lo jala", default=60, min=0, max=100, subtype="PERCENTAGE", update=_pendiente,
        description="Si queda lejos, cuanto se acerca el otro en vez de estirarse el que agarra")
    giro: bpy.props.FloatProperty(name="Girar alrededor", default=0, min=-3.1416, max=3.1416, subtype="ANGLE", update=_pendiente, description="Corre la mano alrededor del cuello")
    altura: bpy.props.IntProperty(name="Subir o bajar", default=0, min=-60, max=60, subtype="PERCENTAGE", update=_pendiente, description="Corre la mano a lo largo del cuello")
    datos: bpy.props.StringProperty()
    pendiente: bpy.props.BoolProperty(default=True)
    lejos: bpy.props.BoolProperty(default=False)


def refrescar():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type in {"DOPESHEET_EDITOR", "VIEW_3D"}:
                a.tag_redraw()


def elegido(escena):
    i = escena.pull_to_pose_bloque
    return escena.pull_to_pose_pelea[i] if 0 <= i < len(escena.pull_to_pose_pelea) else None


def calcular(op, context):
    """Rehace la pelea y avisa como quedo."""
    sc, wm, hecho = context.scene, context.window_manager, [0]
    if context.screen and context.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    total = sum(5 * (max(1, b.hasta - b.desde) + 14) for b in sc.pull_to_pose_pelea) or 1
    wm.progress_begin(0, total)

    def avisar():
        hecho[0] += 1
        wm.progress_update(min(hecho[0], total))
    try:
        r = pelea.recalcular(sc, avisar)
    finally:
        wm.progress_end()
    sc.frame_set(sc.frame_current)
    refrescar()
    if r:
        op.report({"WARNING"}, "En ese cuadro est\u00e1 lejos: acerca los cuerpos o mueve el bloque" if r[0][1] == "lejos" else r[0][1])
    else:
        op.report({"INFO"}, "Listo: la pelea est\u00e1 al d\u00eda")


def a_la_vista(context, b):
    """Si el bloque quedo fuera de la linea de tiempo que se ve, la corre hasta el."""
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type != "DOPESHEET_EDITOR":
                continue
            g = next(r for r in a.regions if r.type == "WINDOW")
            x0, x1 = (g.view2d.view_to_region(x, 0, clip=False)[0] for x in (b.desde, b.hasta))
            if x0 < 0 or x1 > g.width:
                with context.temp_override(window=w, area=a, region=g):
                    bpy.ops.action.view_frame()


def nombres(sc):
    for b in sc.pull_to_pose_pelea:
        b.name = "%s %s" % (dict(AGARRA="Agarra")[b.tipo], dict(CUELLO="cuello")[b.zona])


class POSAR_OT_bloque_nuevo(bpy.types.Operator):
    """Agrega un agarre que empieza en este cuadro: la mano va sola al cuello del otro, y el otro reacciona"""
    bl_idname = "posar.bloque_nuevo"
    bl_label = "Agarra cuello"
    bl_options = {"UNDO", "INTERNAL"}

    def execute(self, context):
        from . import buscar_esqueleto, personaje, otros
        sc = context.scene
        yo = personaje() or buscar_esqueleto(context)
        if yo is None or puente.huesos_que_faltan(yo):
            self.report({"WARNING"}, "Primero selecciona al personaje que agarra")
            return {"CANCELLED"}
        el = sc.pull_to_pose_rival
        if el in (None, yo):
            o = [x for x in otros(yo) if not puente.huesos_que_faltan(x)]
            el = o[0] if len(o) == 1 else None
        if el is None or puente.huesos_que_faltan(el):
            self.report({"WARNING"}, "Elige a quien agarra en \"Otro personaje\"")
            return {"CANCELLED"}
        for o in (yo, el):
            if pelea._viva(o)[0] is None:
                self.report({"WARNING"}, "%s todav\u00eda no tiene animaci\u00f3n. Guarda una pose primero" % o.name)
                return {"CANCELLED"}
        c = sc.frame_current
        bpy.ops.ed.undo_push(message="Antes del bloque")
        b = sc.pull_to_pose_pelea.add()
        b.quien, b.a_quien, b.desde, b.hasta = yo, el, c, c + 24
        nombres(sc)
        sc.pull_to_pose_bloque = len(sc.pull_to_pose_pelea) - 1
        calcular(self, context)
        a_la_vista(context, elegido(sc))
        return {"FINISHED"}


class POSAR_OT_bloque_quitar(bpy.types.Operator):
    """Quita el bloque. La animaci\u00f3n de los dos vuelve a como estaba sin \u00e9l"""
    bl_idname = "posar.bloque_quitar"
    bl_label = "Quitar bloque"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return elegido(context.scene) is not None

    def execute(self, context):
        sc = context.scene
        bpy.ops.ed.undo_push(message="Antes de quitar el bloque")
        sc.pull_to_pose_pelea.remove(sc.pull_to_pose_bloque)
        sc.pull_to_pose_bloque = min(sc.pull_to_pose_bloque, len(sc.pull_to_pose_pelea) - 1)
        calcular(self, context)
        return {"FINISHED"}


class POSAR_OT_bloque_calcular(bpy.types.Operator):
    """Vuelve a calcular a los dos personajes. Lo que retocaste a mano se conserva"""
    bl_idname = "posar.bloque_calcular"
    bl_label = "Actualizar la pelea"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.pull_to_pose_pelea) > 0

    def execute(self, context):
        bpy.ops.ed.undo_push(message="Antes de actualizar la pelea")
        calcular(self, context)
        return {"FINISHED"}


class POSAR_OT_bloque_automatico(bpy.types.Operator):
    """Olvida los retoques de esta mano y vuelve a buscar el agarre"""
    bl_idname = "posar.bloque_automatico"
    bl_label = "Volver al agarre autom\u00e1tico"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return elegido(context.scene) is not None

    def execute(self, context):
        bpy.ops.ed.undo_push(message="Antes del agarre autom\u00e1tico")
        pelea.asentar(context.scene)                    # primero se guardan los demas retoques
        elegido(context.scene).datos = ""
        calcular(self, context)
        return {"FINISHED"}


# ---------------------------------------------------------------- debajo de la linea de tiempo
def _filas(bs):
    """Fila de cada bloque: los que se pisan van uno arriba del otro."""
    r, fin = {}, []
    for i, b in sorted(enumerate(bs), key=lambda x: (x[1].desde, x[1].hasta)):
        k = next((k for k, f in enumerate(fin) if f < b.desde), len(fin))
        if k == len(fin):
            fin.append(0)
        fin[k] = b.hasta
        r[i] = k
    return r


def _piso(context):
    e = context.space_data
    return PISO_MARCAS if len(context.scene.timeline_markers) and getattr(e, "show_markers", False) else PISO


def _cajas(context, region):
    """[(indice, x0, x1, y0, y1)] de cada bloque, en pixeles."""
    s, v = context.preferences.system.ui_scale, region.view2d
    bs = context.scene.pull_to_pose_pelea
    f, piso = _filas(bs), _piso(context)
    r = []
    for i, b in enumerate(bs):
        x0, x1 = (v.view_to_region(x, 0, clip=False)[0] for x in (b.desde, b.hasta))
        y = (piso + f[i] * (ALTO + 4)) * s
        r.append((i, x0, max(x1, x0 + 10 * s), y, y + ALTO * s))
    return r


def _bajo(context, region, x, y):
    s = context.preferences.system.ui_scale
    for i, x0, x1, y0, y1 in reversed(_cajas(context, region)):
        if y0 <= y <= y1 and x0 - 4 * s <= x <= x1 + 4 * s:
            b = min(BORDE * s, (x1 - x0) / 3)
            return i, "ini" if x < x0 + b else "fin" if x > x1 - b else "medio"
    return None


def _caja(sh, x0, y0, x1, y1, c):
    sh.uniform_float("color", c)
    batch_for_shader(sh, "TRIS", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}, indices=[(0, 1, 2), (0, 2, 3)]).draw(sh)


def dibujar():
    context = bpy.context
    sc, region = context.scene, context.region
    if not len(sc.pull_to_pose_pelea) or context.area is None or context.area.type != "DOPESHEET_EDITOR":
        return
    s = context.preferences.system.ui_scale
    gpu.state.blend_set("ALPHA")
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    sh.bind()
    cajas = _cajas(context, region)
    alto = max(c[4] for c in cajas) + 6 * s
    bajo = min(c[3] for c in cajas) - 5 * s
    _caja(sh, 0, bajo, region.width, alto, (.09, .10, .12, .92))
    _caja(sh, 0, alto, region.width, alto + s, (.4, .42, .46, .8))
    for i, x0, x1, y0, y1 in cajas:
        b = sc.pull_to_pose_pelea[i]
        c, enc = COLOR[b.tipo], V.sobre and V.sobre[0] == i
        if b.lejos:
            c = (.78, .42, .10)
        k = 1.22 if enc or V.moviendo == i else 1.0
        sh.bind()
        if sc.pull_to_pose_bloque == i:
            _caja(sh, x0 - 2 * s, y0 - 2 * s, x1 + 2 * s, y1 + 2 * s, (1, 1, 1, .95))
        if b.pendiente:
            k *= .6                                     # apagado: falta actualizar
        _caja(sh, x0, y0, x1, y1, (*(min(1, v * k) for v in c), 1))
        a = min(BORDE * s, (x1 - x0) / 3) * .45
        for x, q in ((x0, "ini"), (x1 - a, "fin")):
            _caja(sh, x, y0, x + a, y1, (1, 1, 1, .85 if V.sobre == (i, q) else .4))
        blf.size(0, 12 * s)
        t = b.name + ("  (sin actualizar)" if b.pendiente else "  (est\u00e1 lejos)" if b.lejos else "")
        blf.enable(0, blf.CLIPPING)
        blf.clipping(0, x0 + a + 3 * s, y0, x1 - a - 2 * s, y1)
        blf.color(0, 1, 1, 1, 1)
        blf.position(0, max(x0, 0) + a + 6 * s, y0 + 6.5 * s, 0)
        blf.draw(0, t)
        blf.disable(0, blf.CLIPPING)
        if V.moviendo == i:
            for x, n in ((x0, b.desde), (x1, b.hasta)):
                t = str(n)
                w = blf.dimensions(0, t)[0]
                sh.bind()
                _caja(sh, x - w / 2 - 4 * s, y1 + 3 * s, x + w / 2 + 4 * s, y1 + 19 * s, (.05, .05, .07, .95))
                blf.position(0, x - w / 2, y1 + 7 * s, 0)
                blf.draw(0, t)
    gpu.state.blend_set("NONE")


def _en_pista(context):
    return context.area and context.area.type == "DOPESHEET_EDITOR" and context.region and context.region.type == "WINDOW" and len(context.scene.pull_to_pose_pelea) > 0


class POSAR_OT_pista_mirar(bpy.types.Operator):
    bl_idname = "posar.pista_mirar"
    bl_label = "Mirar bloques"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _en_pista(context)

    def invoke(self, context, event):
        b = _bajo(context, context.region, event.mouse_region_x, event.mouse_region_y)
        if b != V.sobre:
            V.sobre = b
            context.window.cursor_modal_restore() if b is None or b[1] == "medio" else context.window.cursor_modal_set("MOVE_X")
            context.area.tag_redraw()
        return {"PASS_THROUGH"}


class POSAR_OT_pista_mover(bpy.types.Operator):
    """Mueve el bloque, o lo estira si lo agarras de una punta. Al soltar se recalculan los dos personajes"""
    bl_idname = "posar.pista_mover"
    bl_label = "Mover bloque"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _en_pista(context)

    def invoke(self, context, event):
        b = _bajo(context, context.region, event.mouse_region_x, event.mouse_region_y)
        if b is None:
            return {"PASS_THROUGH"}
        self.i, self.parte = b
        q = context.scene.pull_to_pose_pelea[self.i]
        context.scene.pull_to_pose_bloque = self.i
        self.a, self.b, self.pend = q.desde, q.hasta, q.pendiente
        self.region, self.area = context.region, context.area
        self.x0 = self.region.view2d.region_to_view(event.mouse_region_x, 0)[0]
        V.moviendo = self.i
        context.window_manager.modal_handler_add(self)
        refrescar()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        q = context.scene.pull_to_pose_pelea[self.i]
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            q.desde, q.hasta, q.pendiente = self.a, self.b, self.pend
            return self.cerrar(context, {"CANCELLED"})
        if event.type == "MOUSEMOVE" or event.type == "LEFTMOUSE" and event.value == "RELEASE":
            d = round(self.region.view2d.region_to_view(event.mouse_x - self.region.x, 0)[0] - self.x0)
            a, b = self.a, self.b
            if self.parte != "fin":
                a = a + d if self.parte == "medio" else min(a + d, b - 4)
            if self.parte != "ini":
                b = b + d if self.parte == "medio" else max(b + d, a + 4)
            if (a, b) != (q.desde, q.hasta):
                q.desde, q.hasta = a, b
            if (a, b) == (self.a, self.b):
                q.pendiente = self.pend
            self.area.tag_redraw()
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if (q.desde, q.hasta) == (self.a, self.b):
                return self.cerrar(context, {"CANCELLED"})
            a, b = q.desde, q.hasta                     # el paso de deshacer guarda el bloque donde estaba
            q.desde, q.hasta, q.pendiente = self.a, self.b, self.pend
            bpy.ops.ed.undo_push(message="Antes de mover el bloque")
            q = context.scene.pull_to_pose_pelea[self.i]
            q.desde, q.hasta = a, b
            calcular(self, context)
            return self.cerrar(context, {"FINISHED"})
        return {"RUNNING_MODAL"}

    def cerrar(self, context, r):
        V.moviendo = None
        context.window.cursor_modal_restore()
        refrescar()
        return r


# ---------------------------------------------------------------- panel
class POSAR_UL_bloques(bpy.types.UIList):
    bl_idname = "POSAR_UL_bloques"

    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        f = layout.row()
        f.label(text=item.name, icon="ERROR" if item.lejos else "VIEW_PAN")
        f.label(text="%d a %d" % (item.desde, item.hasta))


class POSAR_PT_pelea(bpy.types.Panel):
    bl_label = "Pista de pelea"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Posar"

    def draw(self, context):
        sc, c = context.scene, self.layout.column()
        f = c.row()
        f.scale_y = 1.4
        f.operator("posar.bloque_nuevo", icon="ADD")
        if not len(sc.pull_to_pose_pelea):
            c.label(text="Empieza en el cuadro en que est\u00e1s")
            return
        c.template_list("POSAR_UL_bloques", "", sc, "pull_to_pose_pelea", sc, "pull_to_pose_bloque", rows=2)
        b = elegido(sc)
        if b is None:
            return
        k = c.column(align=True)
        k.prop(b, "quien", text="Agarra")
        k.prop(b, "a_quien", text="A")
        k.prop(b, "mano")
        f = c.row(align=True)
        f.prop(b, "desde")
        f.prop(b, "hasta")
        c.prop(b, "voluntad", slider=True)
        c.prop(b, "jala", slider=True)
        c.separator()
        c.label(text="Acomodar la mano:")
        k = c.column(align=True)
        k.prop(b, "giro")
        k.prop(b, "altura", slider=True)
        if '"a_mano":true' in b.datos:
            c.operator("posar.bloque_automatico")
        c.separator()
        f = c.row()
        f.scale_y = 1.4
        f.alert = any(x.pendiente for x in sc.pull_to_pose_pelea)
        f.operator("posar.bloque_calcular", icon="FILE_REFRESH")
        c.operator("posar.bloque_quitar", icon="X")


CLASES = (Bloque, POSAR_OT_bloque_nuevo, POSAR_OT_bloque_quitar, POSAR_OT_bloque_calcular, POSAR_OT_bloque_automatico, POSAR_OT_pista_mirar, POSAR_OT_pista_mover, POSAR_UL_bloques, POSAR_PT_pelea)


def register():
    for c in CLASES:
        bpy.utils.register_class(c)
    bpy.types.Scene.pull_to_pose_pelea = bpy.props.CollectionProperty(type=Bloque)
    bpy.types.Scene.pull_to_pose_bloque = bpy.props.IntProperty(default=-1, update=_solo_dibujar)
    if not bpy.app.background:
        DIBUJOS.append(bpy.types.SpaceDopeSheetEditor.draw_handler_add(dibujar, (), "WINDOW", "POST_PIXEL"))
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name="Dopesheet", space_type="DOPESHEET_EDITOR")
        TECLAS.append((km, km.keymap_items.new("posar.pista_mover", "LEFTMOUSE", "PRESS", head=True)))
        TECLAS.append((km, km.keymap_items.new("posar.pista_mirar", "MOUSEMOVE", "ANY", any=True, head=True)))


def unregister():
    for d in DIBUJOS:
        bpy.types.SpaceDopeSheetEditor.draw_handler_remove(d, "WINDOW")
    DIBUJOS.clear()
    for km, k in TECLAS:
        km.keymap_items.remove(k)
    TECLAS.clear()
    del bpy.types.Scene.pull_to_pose_pelea
    del bpy.types.Scene.pull_to_pose_bloque
    for c in reversed(CLASES):
        bpy.utils.unregister_class(c)
