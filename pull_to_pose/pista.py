"""La pista de pelea: los bloques, sus botones y el dibujo debajo de la linea de tiempo."""
import time
import bpy
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from . import pelea, puente

ALTO, BORDE = 34, 9                     # pixeles: alto de un bloque y ancho de la punta que se estira
PISO, PISO_MARCAS = 22, 46              # donde empieza la pista; con marcadores va mas arriba, para no taparlos
COLOR = {"AGARRA": (.18, .62, .34), "GOLPE": (.80, .24, .20)}
DIBUJOS = []
TECLAS = []


class V:
    sobre = None            # (indice, "medio" | "ini" | "fin") bajo el mouse
    moviendo = None         # indice del bloque que se esta moviendo
    avance = None           # mientras calcula: de 0 a 1
    obrero = None
    cambios = 0             # cuantas veces se toco un ajuste
    tocado = 0.0            # cuando fue la ultima


AL_TERMINAR = AL_CANCELAR = None  # los pone uefn.py: que hacer cuando la pelea queda calculada o se cancela
ESPERA = .6                 # segundos sin tocar nada antes de recalcular solo


def _pendiente(self, context):
    self.pendiente = True
    V.cambios += 1
    V.tocado = time.perf_counter()
    if not bpy.app.background and not bpy.app.timers.is_registered(_solo):
        bpy.app.timers.register(_solo, first_interval=ESPERA)
    refrescar()


def _pendiente_nombre(self, context):
    nombres(context.scene)
    _pendiente(self, context)


def _solo():
    """Cuando dejas quietos los ajustes, la pelea se actualiza sola."""
    if V.obrero is not None or V.moviendo is not None:          # ya se esta calculando: ese calculo ve el cambio y empieza de nuevo
        return None
    falta = ESPERA - (time.perf_counter() - V.tocado)
    if falta > 0:
        return falta
    w = bpy.context.window or next(iter(bpy.context.window_manager.windows), None)
    if w is None or not any(b.pendiente for b in w.scene.pull_to_pose_pelea):
        return None
    with bpy.context.temp_override(window=w, screen=w.screen):
        if bpy.ops.posar.bloque_calcular.poll():
            bpy.ops.posar.bloque_calcular("INVOKE_DEFAULT", solo=True)
    return None


def _solo_dibujar(self, context):
    refrescar()


def _es_personaje(self, o):
    return o.type == "ARMATURE" and not puente.huesos_que_faltan(o)


class Bloque(bpy.types.PropertyGroup):
    tipo: bpy.props.EnumProperty(name="Tipo", items=(("AGARRA", "Agarra", "Una mano agarra al otro y no lo suelta hasta el final del bloque"),
                                                        ("GOLPE", "Golpe", "Uno pega y el otro lo acusa")))
    quien: bpy.props.PointerProperty(type=bpy.types.Object, name="Quien agarra", poll=_es_personaje, update=_pendiente)
    a_quien: bpy.props.PointerProperty(type=bpy.types.Object, name="A quien", poll=_es_personaje, update=_pendiente)
    zona: bpy.props.EnumProperty(name="Zona", items=(("CUELLO", "Cuello", "La mano rodea el cuello"),), update=_pendiente)
    mano: bpy.props.EnumProperty(name="Mano", default="CERCA", update=_pendiente, items=(
        ("CERCA", "Autom\u00e1tica", "El addon elige la mano que le queda mejor"), ("DER", "Derecha", ""), ("IZQ", "Izquierda", "")))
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
    donde: bpy.props.EnumProperty(name="D\u00f3nde", default="CABEZA", update=_pendiente_nombre, items=(
        ("CABEZA", "Cabeza", ""), ("PECHO", "Pecho", ""), ("PANZA", "Panza", "")))
    forma: bpy.props.EnumProperty(name="C\u00f3mo", default="RECTO", update=_pendiente, items=(
        ("RECTO", "Recto", "Directo hacia adelante"), ("GANCHO", "Gancho", "Llega de costado"), ("ARRIBA", "Hacia arriba", "Sube desde abajo")))
    fuerza: bpy.props.IntProperty(
        name="Fuerza", default=80, min=10, max=150, subtype="PERCENTAGE", update=_pendiente,
        description="Cuanto gira el que pega y cuanto sacude al otro")
    aguante: bpy.props.IntProperty(
        name="Aguante del otro", default=40, min=0, max=100, subtype="PERCENTAGE", update=_pendiente,
        description="Un cuerpo pesado o firme se mueve menos con el mismo golpe")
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


def mostrar_avance(context, x):
    """Dibuja el avance en la pista, en el panel y en la barra de abajo."""
    V.avance = x
    context.workspace.status_text_set(None if x is None else "Calculando la pelea: %d%%     Esc: cancelar" % (100 * x))
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "DOPESHEET_EDITOR":
                a.tag_redraw()
            elif a.type == "VIEW_3D":
                for g in a.regions:
                    if g.type == "UI":
                        g.tag_redraw()


class Calcula:
    """Lo que comparten los botones que recalculan. El calculo va de a ratitos y la ventana sigue viva; Esc lo cancela y no cambia nada."""
    TRABAJA, PAUSA = .06, .005                          # segundos de calculo por cada vez que se dibuja la ventana
    MIRAR = {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "WINDOW_DEACTIVATE"}

    @classmethod
    def libre(cls):
        return V.obrero is None

    def deshacer_cambio(self, context):
        """Si se cancela: deja los bloques como estaban."""

    def al_terminar(self, context):
        pass

    def en_panel(self, context, event):
        """El mouse esta sobre el panel del addon: ahi se puede seguir moviendo ajustes mientras calcula."""
        for a in context.window.screen.areas if context.window else ():
            if a.type == "VIEW_3D":
                for g in a.regions:
                    if g.type == "UI" and g.x <= event.mouse_x < g.x + g.width and g.y <= event.mouse_y < g.y + g.height:
                        return getattr(g, "active_panel_category", "") == "Posar"
        return False

    def avisar(self, context, r):
        context.scene.frame_set(context.scene.frame_current)
        refrescar()
        if r:
            self.report({"WARNING"}, "En ese cuadro est\u00e1 lejos: acerca los cuerpos o mueve el bloque" if r[0][1] == "lejos" else r[0][1])
        else:
            self.report({"INFO"}, "Listo: la pelea est\u00e1 al d\u00eda")
        self.al_terminar(context)
        if AL_TERMINAR:
            AL_TERMINAR(self, context.scene)

    def de_una_vez(self, context):
        """Sin ventana (guiones): calcula y espera."""
        self.avisar(context, pelea.recalcular(context.scene))
        return {"FINISHED"}

    def empezar(self, context, ya_modal=False):
        """ya_modal: el boton ya estaba recibiendo el mouse. Registrarlo dos veces deja a Blender colgado."""
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        self.obra = pelea.Obra(context.scene)
        if self.obra.error:
            self.report({"WARNING"}, self.obra.error)
            self.deshacer_cambio(context)
            return {"CANCELLED"}
        V.obrero = pelea.Obrero(self.obra.calcular)
        self.cambios = V.cambios
        self.reloj = context.window_manager.event_timer_add(self.PAUSA, window=context.window)
        self.parte_hecha, self.dibujado = 0.0, 0.0
        if not ya_modal:
            context.window_manager.modal_handler_add(self)
        mostrar_avance(context, 0.0)
        return {"RUNNING_MODAL"}

    def calculando(self, context, event):
        """Un paso del calculo. Va dentro de modal."""
        if event.type == "ESC" and event.value == "PRESS":
            V.obrero.parar()
            self.soltar(context)
            self.deshacer_cambio(context)
            if AL_CANCELAR:
                AL_CANCELAR()
            refrescar()
            self.report({"INFO"}, "Cancelado: la animaci\u00f3n qued\u00f3 como estaba")
            return {"CANCELLED"}
        if event.type != "TIMER":
            pasa = event.type in self.MIRAR or event.type == "LEFTMOUSE" and event.value == "RELEASE" or self.en_panel(context, event)
            return {"PASS_THROUGH"} if pasa else {"RUNNING_MODAL"}
        if V.cambios != self.cambios:                           # cambio un ajuste: lo que iba ya no sirve
            if time.perf_counter() - V.tocado < ESPERA:
                return {"RUNNING_MODAL"}
            V.obrero.parar()
            self.soltar(context)
            self.iba = self.desde_cuenta = 0
            self.empezar(context, True)
            return {"RUNNING_MODAL"} if V.obrero else {"CANCELLED"}
        if not V.obrero.seguir(self.TRABAJA):
            if self.obra.va != getattr(self, "iba", 0):
                self.iba, self.desde_cuenta = self.obra.va, V.obrero.cuenta
            self.parte_hecha = max(self.parte_hecha, self.obra.avance(V.obrero.cuenta - getattr(self, "desde_cuenta", 0)))
            if time.perf_counter() - self.dibujado > .3:        # dibujar tambien cuesta: con tres veces por segundo alcanza
                self.dibujado = time.perf_counter()
                mostrar_avance(context, self.parte_hecha)
            return {"RUNNING_MODAL"}
        error = V.obrero.error
        self.soltar(context)
        if error:
            print(error)
            if AL_CANCELAR:
                AL_CANCELAR()
            self.deshacer_cambio(context)
            refrescar()
            self.report({"ERROR"}, "No se pudo calcular la pelea; la animaci\u00f3n qued\u00f3 como estaba. El detalle est\u00e1 en la consola")
            return {"CANCELLED"}
        self.avisar(context, self.obra.terminar())
        return {"FINISHED"}

    def modal(self, context, event):
        return self.calculando(context, event)

    def soltar(self, context):
        context.window_manager.event_timer_remove(self.reloj)
        V.obrero = None
        mostrar_avance(context, None)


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


def contra(context, yo):
    """El otro personaje: el elegido, o el unico que hay."""
    from . import otros
    el = context.scene.pull_to_pose_rival
    if el in (None, yo):
        o = [x for x in otros(yo) if not puente.huesos_que_faltan(x)]
        el = o[0] if len(o) == 1 else None
    return el


def cubierto(sc, yo, el):
    """Indice del agarre que ya hay en este cuadro entre esos dos, o None."""
    c = sc.frame_current
    return next((i for i, b in enumerate(sc.pull_to_pose_pelea) if b.quien == yo and b.a_quien == el and b.tipo == "AGARRA" and b.desde <= c <= b.hasta), None)


GUARDA = ("name", "tipo", "quien", "a_quien", "zona", "mano", "desde", "hasta", "voluntad", "jala", "giro", "altura", "donde", "forma", "fuerza", "aguante", "datos", "lejos", "pendiente")


def nombres(sc):
    for b in sc.pull_to_pose_pelea:
        b.name = "Golpe %s" % dict(CABEZA="cabeza", PECHO="pecho", PANZA="panza")[b.donde] if b.tipo == "GOLPE" else "Agarra cuello"


class Agrega(Calcula):                                 # sin registrar: si un boton hereda de otro ya registrado, Blender apaga el primero
    TIPO, DURA = "", 0

    @classmethod
    def poll(cls, context):
        return cls.libre()

    def execute(self, context):
        return self.de_una_vez(context) if self.agregar(context) else {"CANCELLED"}

    def invoke(self, context, event):
        return self.empezar(context) if self.agregar(context) else {"CANCELLED"}

    def agregar(self, context):
        from . import buscar_esqueleto, personaje, otros
        sc = context.scene
        yo = personaje() or buscar_esqueleto(context)
        if yo is None or puente.huesos_que_faltan(yo):
            self.report({"WARNING"}, "Primero selecciona al personaje que %s" % ("pega" if self.TIPO == "GOLPE" else "agarra"))
            return False
        el = bpy.data.objects.get(self.a_quien) if self.a_quien else contra(context, yo)
        if el is None or puente.huesos_que_faltan(el):
            self.report({"WARNING"}, "Elige contra qui\u00e9n")
            return False
        c = sc.frame_current
        if self.TIPO == "GOLPE":
            ya = next((i for i, b in enumerate(sc.pull_to_pose_pelea) if b.tipo == "GOLPE" and b.quien == yo and abs(b.desde - c) < 8), None)
            if ya is not None:
                sc.pull_to_pose_bloque = ya
                self.report({"WARNING"}, "Ya hay un golpe muy cerca de este cuadro. Mu\u00e9velo, o ve 8 cuadros m\u00e1s adelante")
                return False
        ya = cubierto(sc, yo, el) if self.TIPO == "AGARRA" else None
        if ya is not None:
            sc.pull_to_pose_bloque = ya
            self.report({"WARNING"}, "En este cuadro ya hay un agarre. Mu\u00e9velo, o ve a otro cuadro para agregar uno nuevo")
            return False
        bpy.ops.ed.undo_push(message="Antes del bloque")
        self.nuevos = [o for o in (yo, el) if pelea.primera_clave(o, c)]      # sin claves: se parte de la pose que se ve
        b = sc.pull_to_pose_pelea.add()
        b.tipo = self.TIPO
        b.quien, b.a_quien, b.desde, b.hasta = yo, el, c, c + self.DURA
        if self.mano:
            b.mano = self.mano
        nombres(sc)
        sc.pull_to_pose_bloque = len(sc.pull_to_pose_pelea) - 1
        a_la_vista(context, elegido(sc))
        return True

    def deshacer_cambio(self, context):
        sc = context.scene
        sc.pull_to_pose_pelea.remove(len(sc.pull_to_pose_pelea) - 1)
        sc.pull_to_pose_bloque = len(sc.pull_to_pose_pelea) - 1
        if not len(sc.pull_to_pose_pelea):
            pelea.recalcular(sc)                        # era el primero: no quedan animaciones guardadas
        for o in self.nuevos:
            pelea.sin_claves(o)


class POSAR_OT_bloque_nuevo(Agrega, bpy.types.Operator):
    """Agrega un agarre que empieza en este cuadro: la mano va sola al cuello del otro, y el otro reacciona"""
    bl_idname = "posar.bloque_nuevo"
    bl_label = "Agarra cuello"
    bl_options = {"UNDO", "INTERNAL"}
    mano: bpy.props.StringProperty(options={"SKIP_SAVE"})           # si la llevaste con el mouse: que mano y a quien
    a_quien: bpy.props.StringProperty(options={"SKIP_SAVE"})
    TIPO, DURA = "AGARRA", 24


class POSAR_OT_golpe_nuevo(Agrega, bpy.types.Operator):
    """Agrega un golpe que pega en este cuadro: tu personaje prepara antes, pega aqu\u00ed, y el otro reacciona"""
    bl_idname = "posar.golpe_nuevo"
    bl_label = "Golpe"
    bl_options = {"UNDO", "INTERNAL"}
    mano: bpy.props.StringProperty(options={"SKIP_SAVE"})           # si la llevaste con el mouse: que mano y a quien
    a_quien: bpy.props.StringProperty(options={"SKIP_SAVE"})
    TIPO, DURA = "GOLPE", 22


class POSAR_OT_bloque_quitar(Calcula, bpy.types.Operator):
    """Quita el bloque. La animaci\u00f3n de los dos vuelve a como estaba sin \u00e9l"""
    bl_idname = "posar.bloque_quitar"
    bl_label = "Quitar bloque"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return cls.libre() and elegido(context.scene) is not None

    def execute(self, context):
        self.sacar(context)
        return self.de_una_vez(context)

    def invoke(self, context, event):
        self.sacar(context)
        return self.empezar(context)

    def sacar(self, context):
        sc = context.scene
        bpy.ops.ed.undo_push(message="Antes de quitar el bloque")
        i = sc.pull_to_pose_bloque
        self.era, self.lugar = {k: getattr(elegido(sc), k) for k in GUARDA}, i
        pelea.asentar(sc)                               # los retoques de este bloque se guardan antes de sacarlo
        sc.pull_to_pose_pelea.remove(i)
        sc.pull_to_pose_bloque = min(i, len(sc.pull_to_pose_pelea) - 1)

    def deshacer_cambio(self, context):
        sc = context.scene
        b = sc.pull_to_pose_pelea.add()
        for k, v in self.era.items():
            setattr(b, k, v)
        sc.pull_to_pose_pelea.move(len(sc.pull_to_pose_pelea) - 1, self.lugar)
        sc.pull_to_pose_bloque = self.lugar


class POSAR_OT_bloque_calcular(Calcula, bpy.types.Operator):
    """Vuelve a calcular a los dos personajes. Lo que retocaste a mano se conserva"""
    bl_idname = "posar.bloque_calcular"
    bl_label = "Actualizar la pelea"
    bl_options = {"UNDO", "INTERNAL"}
    solo: bpy.props.BoolProperty(options={"SKIP_SAVE"})             # lo llamo el addon despues de un ajuste, que ya guardo su paso de deshacer

    @classmethod
    def poll(cls, context):
        return cls.libre() and len(context.scene.pull_to_pose_pelea) > 0

    def execute(self, context):
        bpy.ops.ed.undo_push(message="Antes de actualizar la pelea")
        return self.de_una_vez(context)

    def invoke(self, context, event):
        if not self.solo:
            bpy.ops.ed.undo_push(message="Antes de actualizar la pelea")
        return self.empezar(context)


class POSAR_OT_bloque_automatico(Calcula, bpy.types.Operator):
    """Olvida los retoques de esta mano y vuelve a buscar el agarre"""
    bl_idname = "posar.bloque_automatico"
    bl_label = "Volver al agarre autom\u00e1tico"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return cls.libre() and elegido(context.scene) is not None

    def execute(self, context):
        self.olvidar(context)
        return self.de_una_vez(context)

    def invoke(self, context, event):
        self.olvidar(context)
        return self.empezar(context)

    def olvidar(self, context):
        bpy.ops.ed.undo_push(message="Antes del agarre autom\u00e1tico")
        pelea.asentar(context.scene)                    # primero se guardan los demas retoques
        self.i, self.datos = context.scene.pull_to_pose_bloque, elegido(context.scene).datos
        elegido(context.scene).datos = ""

    def deshacer_cambio(self, context):
        context.scene.pull_to_pose_pelea[self.i].datos = self.datos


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
        if V.avance is not None and b.pendiente:
            _caja(sh, x0, y0, x0 + (x1 - x0) * V.avance, y1, (*c, 1))
        blf.size(0, 15 * s)
        t = b.name + ("  %d%%  (Esc cancela)" % (100 * V.avance) if V.avance is not None and b.pendiente else "  (sin actualizar)" if b.pendiente else "  (est\u00e1 lejos)" if b.lejos else "")
        blf.enable(0, blf.CLIPPING)
        blf.clipping(0, x0 + a + 3 * s, y0, x1 - a - 2 * s, y1)
        blf.color(0, 1, 1, 1, 1)
        blf.position(0, max(x0, 0) + a + 6 * s, y0 + 12 * s, 0)
        blf.draw(0, t)
        blf.disable(0, blf.CLIPPING)
        if V.moviendo == i:
            for x, n in ((x0, b.desde), (x1, b.hasta)):
                t = str(n)
                w = blf.dimensions(0, t)[0]
                sh.bind()
                _caja(sh, x - w / 2 - 4 * s, y1 + 3 * s, x + w / 2 + 4 * s, y1 + 19 * s, (.05, .05, .07, .95))
                blf.position(0, x - w / 2, y1 + 6 * s, 0)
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


class POSAR_OT_pista_mover(Calcula, bpy.types.Operator):
    """Mueve el bloque, o lo estira si lo agarras de una punta. Al soltar se recalculan los dos personajes"""
    bl_idname = "posar.pista_mover"
    bl_label = "Mover bloque"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return cls.libre() and _en_pista(context)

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

    def deshacer_cambio(self, context):
        q = context.scene.pull_to_pose_pelea[self.i]
        q.desde, q.hasta, q.pendiente = self.a, self.b, self.pend

    def modal(self, context, event):
        if V.moviendo is None:
            return self.calculando(context, event)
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
            self.cerrar(context, None)
            return self.empezar(context, True)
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
        f.label(text=item.name, icon="ERROR" if item.lejos else "FORCE_FORCE" if item.tipo == "GOLPE" else "VIEW_PAN")
        f.label(text="%d a %d" % (item.desde, item.hasta))


def panel(c, context, yo):
    """La parte de la pelea en el panel: el boton, y del agarre elegido solo lo que mas se usa."""
    sc = context.scene
    f = c.row()
    f.scale_y = 1.6
    f.operator("posar.bloque_nuevo", icon="VIEW_PAN")
    f.operator("posar.golpe_nuevo", icon="FORCE_FORCE")
    bs = sc.pull_to_pose_pelea
    b = elegido(sc)
    if not len(bs):
        return
    if len(bs) > 1:
        c.template_list("POSAR_UL_bloques", "", sc, "pull_to_pose_pelea", sc, "pull_to_pose_bloque", rows=2)
    if b is None:
        return
    k = c.box().column()
    f = k.row()
    f.label(text=("Pega en el %d, hasta el %d" if b.tipo == "GOLPE" else "Del cuadro %d al %d") % (b.desde, b.hasta), icon="ERROR" if b.lejos else "NONE")
    f.operator("posar.bloque_quitar", text="", icon="TRASH")
    if b.lejos:
        k.label(text="Est\u00e1 lejos: acerca los cuerpos")
    if b.tipo == "GOLPE":
        k.row().prop(b, "donde", expand=True)
        k.row().prop(b, "forma", expand=True)
        k.prop(b, "fuerza", slider=True)
    else:
        k.prop(b, "voluntad", slider=True)
        k.label(text="Con la mano:")
        k.row().prop(b, "mano", expand=True)
    if V.obrero is None and any(x.pendiente for x in bs):       # solo si cancelaste con Esc o deshiciste
        f = k.row()
        f.alert = True
        f.operator("posar.bloque_calcular", icon="FILE_REFRESH")
    t, k = k.panel("posar_agarre_fino", default_closed=True)
    t.label(text="Ajustes de este golpe" if b.tipo == "GOLPE" else "Ajustes de este agarre")
    if k and b.tipo == "GOLPE":
        k.prop(b, "aguante", slider=True)
        k.label(text="Con la mano:")
        k.row().prop(b, "mano", expand=True)
        f = k.row(align=True)
        f.prop(b, "desde", text="Pega en")
        f.prop(b, "hasta", text="Se repone en")
        k.prop(b, "quien", text="Pega")
        k.prop(b, "a_quien", text="A")
    elif k:
        f = k.row(align=True)
        f.prop(b, "desde")
        f.prop(b, "hasta")
        k.prop(b, "jala", slider=True)
        k.prop(b, "giro")
        k.prop(b, "altura", slider=True)
        k.prop(b, "quien", text="Agarra")
        k.prop(b, "a_quien", text="A")
        if '"a_mano":true' in b.datos:
            k.operator("posar.bloque_automatico")


CLASES = (Bloque, POSAR_OT_bloque_nuevo, POSAR_OT_golpe_nuevo, POSAR_OT_bloque_quitar, POSAR_OT_bloque_calcular, POSAR_OT_bloque_automatico, POSAR_OT_pista_mirar, POSAR_OT_pista_mover, POSAR_UL_bloques)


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
    if bpy.app.timers.is_registered(_solo):
        bpy.app.timers.unregister(_solo)
    if V.obrero:
        V.obrero.parar()
        V.obrero = V.avance = None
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
