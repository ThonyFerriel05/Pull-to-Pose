"""Pull to Pose: posa el personaje jalando su cuerpo con el mouse."""
import math
import time
import numpy as np
import bpy
import gpu
import blf
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils as V
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from . import cuerpo as C, puente, dedos, reparto, choque, agarre, peso, pelea, pista, piso, uefn, huesos, salto, fijas
from .arrastre import Arrastre, FIJABLES, MIEMBROS
from .natural import Natural

DER, IZQ, MED = (1.0, .62, .12), (.62, .45, 1.0), (.55, .9, .25)
# nombre: (hueso, fraccion del largo, radio en pixeles, color, se puede girar)
PUNTOS = {
    "mano_l": ("hand_l", .7, 10, IZQ, True), "mano_r": ("hand_r", .7, 10, DER, True),
    "pie_l": ("foot_l", .35, 10, IZQ, True), "pie_r": ("foot_r", .35, 10, DER, True),
    "cadera": ("pelvis", 0, 12, MED, True), "pecho": ("spine_05", .3, 11, MED, False), "cabeza": ("head", .5, 11, MED, True),
    "hombro_l": ("upperarm_l", 0, 8, IZQ, False), "hombro_r": ("upperarm_r", 0, 8, DER, False),
    "codo_l": ("lowerarm_l", 0, 7, IZQ, False), "codo_r": ("lowerarm_r", 0, 7, DER, False),
    "rodilla_l": ("calf_l", 0, 7, IZQ, False), "rodilla_r": ("calf_r", 0, 7, DER, False),
}
NOMBRE = {"hombro_l": "hombro izquierdo", "hombro_r": "hombro derecho", "mano_l": "mano izquierda", "mano_r": "mano derecha", "pie_l": "pie izquierdo", "pie_r": "pie derecho",
          "codo_l": "codo izquierdo", "codo_r": "codo derecho", "rodilla_l": "rodilla izquierda", "rodilla_r": "rodilla derecha"}
FIJA = {n: d[0] for n, d in PUNTOS.items()}     # todo lo que se agarra se puede dejar quieto
EJES = ((1, .25, .3), (.5, .85, .2), (.25, .55, 1))
RADIO_ARO = 62


class Estado:
    activo = False
    arm = ""
    elegido = None
    sobre = None            # (tipo, dato) bajo el mouse
    jalando = None          # (inicio, destino) para dibujar la guia
    dibujo = None
    natural = None
    cuadro = None           # cuadro del ultimo paso de deshacer
    cuellos = ()            # cuellos donde se puede soltar la mano que se esta jalando
    piso = False            # lo ultimo que se uso fue el circulo del piso
    blanco = None           # nombre del que se agarraria si sueltas ahora
    contacto = None         # (estado, lugar de la mano, puntas que tocan) mientras se jala
    finos = False           # apagaste los huesos anchos: Posar no los vuelve a prender
    vista = 0               # la vista 3D donde se posa; las demas quedan limpias


E = Estado


def personaje():
    o = bpy.data.objects.get(E.arm) if E.activo else None
    return o if o and o.type == "ARMATURE" and o.visible_get() else None


def es_mi_vista(context):
    """Los puntos van solo en la vista donde apretaste Posar, y no si apagaste las guias (overlays) de esa vista."""
    a = context.area
    if a is None or a.type != "VIEW_3D" or not a.spaces.active.overlay.show_overlays:
        return False
    vistas = [x for x in context.screen.areas if x.type == "VIEW_3D"]
    if E.vista not in [x.as_pointer() for x in vistas]:         # cambiaste de pestana de trabajo: va a la mas grande
        E.vista = max(vistas, key=lambda x: x.width * x.height).as_pointer()
    return a.as_pointer() == E.vista


def buscar_esqueleto(context):
    o = context.object
    if o and o.type != "ARMATURE":
        o = o.find_armature() or o.parent
    return o if o and o.type == "ARMATURE" else None


def rival(context):
    """El otro personaje, si hay uno elegido y se puede empujar."""
    o, a = context.scene.pull_to_pose_rival, personaje()
    sirve = o and a and o != a and o.type == "ARMATURE" and o.visible_get() and choque.mallas(o)
    return o if sirve else None


def otros(arm):
    return [o for o in bpy.context.view_layer.objects if o.type == "ARMATURE" and o != arm and o.visible_get() and choque.mallas(o)]


def fijos(arm):
    return {m: bool(getattr(bpy.context.window_manager.pull_to_pose, m)) for m in FIJABLES}


def clavados(arm):
    return [m for m, v in fijos(arm).items() if v]


def aviso_agarre(r, ini, fin):
    lados, a, b = r
    t = "Agarrado del cuadro %d al %d" % (a, b)
    return t + (". Mas lejos no llega" if a > ini or b < fin else "")


def muy_pegado(op, context, arm):
    """Avisa y devuelve True si este cuadro esta demasiado cerca de una pose fija."""
    t = context.scene.frame_current
    f = fijas.pegada(arm, t)
    if f is None:
        return False
    op.report({"WARNING"}, "Muy pegado a tu pose del %d. Ve al %d, o edita el %d" % (f, fijas.siguiente(arm, t), f))
    return True


def se_ve_seguro(n, fj):
    """Los de manos y pies siempre; los demas solo si estan puestos o si pasas el mouse, para no tapar al personaje."""
    return FIJA[n] in MIEMBROS or fj[FIJA[n]] or E.elegido == n or (E.sobre is not None and E.sobre[1] == n)


def lugar(arm, nombre):
    h, f, *_ = PUNTOS[nombre]
    pb = arm.pose.bones[h]
    return arm.matrix_world @ (pb.matrix @ Vector((0, f * pb.bone.length, 0)))


def esc(context):
    return context.preferences.system.ui_scale


def tam_pixel(region, rv3d, p):
    a = V.location_3d_to_region_2d(region, rv3d, p)
    if a is None:
        return None
    b = V.region_2d_to_location_3d(region, rv3d, (a.x + 100, a.y), p)
    return (b - p).length / 100


def aros(context, arm, region, rv3d):
    """Aros de giro de la parte elegida: [(eje en el mundo, puntos 3D)]."""
    if E.elegido is None or not PUNTOS[E.elegido][4]:
        return None, []
    pb = arm.pose.bones[PUNTOS[E.elegido][0]]
    p = arm.matrix_world @ pb.head
    t = tam_pixel(region, rv3d, p)
    if t is None:
        return None, []
    R = (arm.matrix_world.to_3x3() @ pb.matrix.to_3x3()).normalized()
    r = t * RADIO_ARO * esc(context)
    res = []
    for k in range(3):
        u, v = R.col[(k + 1) % 3], R.col[(k + 2) % 3]
        res.append((R.col[k].copy(), [p + r * (math.cos(a) * u + math.sin(a) * v) for a in np.linspace(0, 2 * math.pi, 49)]))
    return p, res


def puntas(arm, region, rv3d, s):
    """Puntos de los dedos de la mano elegida: [(lado, cual, pixel)]. Solo si se ve lo bastante grande."""
    if E.elegido not in ("mano_l", "mano_r"):
        return []
    lado, r = E.elegido[-1], []
    m = V.location_3d_to_region_2d(region, rv3d, arm.matrix_world @ arm.pose.bones["hand_" + lado].head)
    for i, d in enumerate(agarre.cadenas(arm, lado)):
        q = V.location_3d_to_region_2d(region, rv3d, arm.matrix_world @ arm.pose.bones[d[-1]].tail)
        if q is not None:
            r.append((lado, i, q))
    if m is None or not r or max((q - m).length for _l, _i, q in r) < 45 * s:
        return []
    return r


def cuellos(context, arm):
    """Los cuellos que se pueden agarrar en este cuadro: [(nombre, base, cabeza)] en el mundo."""
    if not context.window_manager.pull_to_pose.iman or not pista.Calcula.libre():
        return []
    r = []
    for o in otros(arm):
        if not puente.huesos_que_faltan(o) and pista.cubierto(context.scene, arm, o) is None:
            r.append((o.name, *(o.matrix_world @ o.pose.bones[h].head for h in pelea.ZONAS["CUELLO"])))
    return r


def en_pantalla(region, rv3d, cuello, s):
    """Centro y radio en pixeles del cuello, para soltar la mano encima."""
    _n, a, b = cuello
    p, q = (V.location_3d_to_region_2d(region, rv3d, x) for x in (a, b))
    t = tam_pixel(region, rv3d, (a + b) / 2)
    if p is None or q is None or not t:
        return None
    return (p + q) / 2, max(.9 * (b - a).length / t, 16 * s)


def pos_seguro(q, r, s):
    return Vector((q.x + (r + 9) * s, q.y + (r + 9) * s))


def parejas(arm):
    return [o for o in otros(arm) if not puente.huesos_que_faltan(o)]


def a_linea(m, q):
    """Distancia en pixeles del mouse a una linea de puntos."""
    r = 1e9
    for a, b in zip(q, q[1:]):
        if a is not None and b is not None:
            ab = b - a
            u = max(0, min(1, (m - a).dot(ab) / max(ab.length_squared, 1e-6)))
            r = min(r, (a + ab * u - m).length)
    return r


def bajo_mouse(context, xy, cuerpo=False):
    """Que hay bajo el mouse. Primero el seguro, luego los puntos, los aros y al final el cuerpo."""
    arm = personaje()
    region, rv3d = context.region, context.region_data
    if arm is None or rv3d is None or not es_mi_vista(context):
        return None
    m, s, fj = Vector(xy), esc(context), fijos(arm)
    cerca = min(((q - m).length, l, i) for l, i, q in ps) if (ps := puntas(arm, region, rv3d, s)) else None
    if cerca and cerca[0] < 9 * s:
        return ("dedo", (cerca[1], cerca[2]))
    mejor = None
    for n, (h, f, r, c, g) in PUNTOS.items():
        q = V.location_3d_to_region_2d(region, rv3d, lugar(arm, n))
        if q is None:
            continue
        d = (q - m).length
        if se_ve_seguro(n, fj) and (pos_seguro(q, r, s) - m).length < 8 * s and d > r * .8 * s:
            return ("seguro", n)
        if d < (r + 7) * s:
            # si se superponen, gana el que esta mas cerca de la camara
            hondo = -(rv3d.view_matrix @ lugar(arm, n)).z
            d = (round(max(d - r * s * .5, 0) / (5 * s)), hondo)
            if mejor is None or d < mejor[0]:
                mejor = (d, n)
    if mejor:
        return ("punto", mejor[1])
    _, ar = aros(context, arm, region, rv3d)
    mejor = None
    vista = rv3d.view_rotation @ Vector((0, 0, 1))
    for k, (eje, pts) in enumerate(ar):
        canto = 6 * s * (1 - abs(eje.dot(vista)))       # donde se cruzan dos aros, gana el que se ve de frente
        q = [V.location_3d_to_region_2d(region, rv3d, p) for p in pts]
        d = a_linea(m, q)
        if d < 7 * s and (mejor is None or d + canto < mejor[0]):
            mejor = (d + canto, k)
    if mejor:
        return ("aro", mejor[1])
    for o in [arm] + parejas(arm):                      # el circulo del piso, de los dos
        q = V.location_3d_to_region_2d(region, rv3d, piso.manija(o)[1])
        if q is not None and (q - m).length < 11 * s:
            return ("piso", (o.name, "girar"))
        if a_linea(m, [V.location_3d_to_region_2d(region, rv3d, p) for p in piso.aro(o)]) < 8 * s:
            return ("piso", (o.name, "mover"))
    if context.window_manager.pull_to_pose.huesos:
        h = huesos.bajo_mouse(region, rv3d, arm, m, 9 * s)
        if h:
            return ("cuerpo", h) if cuerpo else ("hueso", h[0])
    return rayo(context, arm, xy) if cuerpo else None


def rayo(context, arm, xy):
    region, rv3d = context.region, context.region_data
    dg = context.evaluated_depsgraph_get()
    o = V.region_2d_to_origin_3d(region, rv3d, xy)
    d = V.region_2d_to_vector_3d(region, rv3d, xy)
    ok, p, _n, cara, ob, _m = context.scene.ray_cast(dg, o, d)
    if not ok or ob is None or ob.type != "MESH":
        return None
    ob = ob.original
    if ob.find_armature() != arm:
        return None
    ev = ob.evaluated_get(dg)
    me = ev.data
    peso = {}
    for v in me.polygons[cara].vertices:
        for g in me.vertices[v].groups:
            peso[g.group] = peso.get(g.group, 0) + g.weight
    for g in sorted(peso, key=peso.get, reverse=True):
        b = arm.data.bones.get(ob.vertex_groups[g].name)
        while b and b.name not in C.CUERPO:
            b = b.parent
        if b:
            return ("cuerpo", (b.name, p.copy()))
    return None


# ---------------------------------------------------------------- dibujo
def poli(sh, pts, color):
    c = Vector((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)))
    v = [c] + [Vector(p) for p in pts]
    n = len(pts)
    sh.uniform_float("color", color)
    batch_for_shader(sh, "TRIS", {"pos": v}, indices=[(0, i + 1, (i + 1) % n + 1) for i in range(n)]).draw(sh)


def forma(q, r, lados, giro=0.0):
    return [(q[0] + r * math.cos(giro + 2 * math.pi * i / lados), q[1] + r * math.sin(giro + 2 * math.pi * i / lados)) for i in range(lados)]


def linea(pts, color, ancho):
    sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    sh.uniform_float("lineWidth", ancho)
    sh.uniform_float("color", color)
    batch_for_shader(sh, "LINE_STRIP", {"pos": [(p[0], p[1], 0) for p in pts]}).draw(sh)


def dibujar():
    context = bpy.context
    arm = personaje()
    region, rv3d = context.region, context.region_data
    if arm is None or rv3d is None or not es_mi_vista(context) or puente.huesos_que_faltan(arm):
        return
    if context.screen.is_animation_playing and not context.screen.is_scrubbing:
        return                                          # al reproducir no se dibuja nada: va mas fluido y se ve la animacion
    s = esc(context)
    fj = fijos(arm)
    gpu.state.blend_set("ALPHA")
    if context.window_manager.pull_to_pose.huesos:
        huesos.dibujar(region, rv3d, arm, parejas(arm), E.sobre[1] if E.sobre and E.sobre[0] == "hueso" else None)
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    if not E.jalando:
        dibujar_piso(region, rv3d, sh, s, arm)
        centro, ar = aros(context, arm, region, rv3d)
        vista = rv3d.view_rotation @ Vector((0, 0, 1))
        for k, (eje, pts) in enumerate(ar):
            q = [V.location_3d_to_region_2d(region, rv3d, p) for p in pts]
            enc = E.sobre == ("aro", k)
            for i in range(len(q) - 1):
                if q[i] is None or q[i + 1] is None:
                    continue
                frente = (pts[i] - centro).dot(vista) > -1e-4 or abs(eje.dot(vista)) > .95
                linea(q[i:i + 2], (*EJES[k], 1.0 if enc else (.85 if frente else .22)), (4.5 if enc else 2.2) * s)
    else:
        a, b = (V.location_3d_to_region_2d(region, rv3d, p) for p in E.jalando)
        if a and b and (a - b).length > 4:
            linea([a, b], (1, 1, 1, .55), 1.5 * s)
    sh.bind()
    for n, (h, f, r, c, g) in PUNTOS.items():
        q = V.location_3d_to_region_2d(region, rv3d, lugar(arm, n))
        if q is None:
            continue
        enc = E.sobre is not None and E.sobre[0] == "punto" and E.sobre[1] == n
        rr = (r + (3 if enc else 0)) * s
        lados, gi = (4, 0) if r < 8 else (6, math.pi / 6) if n in ("cadera", "pecho", "cabeza") else (24, 0)
        sh.bind()
        poli(sh, forma(q, rr + 2.5 * s, lados, gi), (1, 1, 1, 1) if enc or E.elegido == n else (.05, .05, .07, .85))
        poli(sh, forma(q, rr, lados, gi), (*c, 1.0))
        if se_ve_seguro(n, fj):
            t = pos_seguro(q, r, s)
            fijo = fj[FIJA[n]]
            enc = E.sobre == ("seguro", n)
            k = (7.5 if enc else 6) * s
            poli(sh, forma(t, k + 2 * s, 4, math.pi / 4), (.05, .05, .07, .9))
            poli(sh, forma(t, k, 4, math.pi / 4), (1, 1, 1, 1))
            if not fijo:
                poli(sh, forma(t, k - 2.5 * s, 4, math.pi / 4), (.12, .12, .15, 1))
    if not E.jalando or E.sobre and E.sobre[0] == "dedo":
        for l, i, q in puntas(arm, region, rv3d, s):
            enc = E.sobre == ("dedo", (l, i))
            sh.bind()
            poli(sh, forma(q, (8 if enc else 6) * s, 16), (1, 1, 1, 1) if enc else (.05, .05, .07, .9))
            poli(sh, forma(q, (5.5 if enc else 4.2) * s, 16), (*(IZQ if l == "l" else DER), 1))
    if E.blanco is None:
        dibujar_contacto(region, rv3d, sh, s)
    for x in E.cuellos:
        z = en_pantalla(region, rv3d, x, s)
        if z:
            cartel(sh, z[0], z[1], "Suelta y lo agarra" if E.blanco == x[0] else "Trae la mano aqu\u00ed", (.3, 1, .45) if E.blanco == x[0] else (1, 1, 1), 4.5 if E.blanco == x[0] else 2, s)
    blf.size(0, 13 * s)
    blf.color(0, 1, 1, 1, .9)
    blf.position(0, 60 * s, 18 * s, 0)
    pr = context.window_manager.pull_to_pose
    if E.sobre and E.sobre[0] == "piso":
        blf.draw(0, "%s a %s entero: %s.   Esc cancela." % ("Gira" if E.sobre[1][1] == "girar" else "Mueve", E.sobre[1][0], "toda la animaci\u00f3n" if pr.piso == "TODA" else "solo este cuadro"))
    elif fijas.pegada(personaje(), context.scene.frame_current) is not None:
        t = context.scene.frame_current
        blf.color(0, 1, .65, .25, 1)
        blf.draw(0, "Muy pegado a tu pose del %d. Ve al %d para la siguiente." % (fijas.pegada(personaje(), t), fijas.siguiente(personaje(), t)))
    else:
        blf.draw(0, "Esc cancela" if E.jalando else "Jala un punto o el cuerpo.   Cuadrito blanco = esa parte no se mueve.")
    gpu.state.blend_set("NONE")


AVISO = {"AGARRA": ("Agarra", (.3, 1, .45)), "RESBALA": ("Resbala", (1, .85, .2)), "ADENTRO": ("Lo atraviesa", (1, .3, .3)), "EMPUJA": ("Empuja", (1, .6, .15))}


def dibujar_piso(region, rv3d, sh, s, arm):
    for o in [arm] + parejas(arm):
        q = [V.location_3d_to_region_2d(region, rv3d, p) for p in piso.aro(o)]
        enc = E.sobre[1][1] if E.sobre and E.sobre[0] == "piso" and E.sobre[1][0] == o.name else ""
        c = (.35, .8, 1) if o == arm else (.8, .8, .85)
        if None not in q:
            linea(q, (0, 0, 0, .45), 5 * s)
            linea(q, (*c, 1 if enc == "mover" else .75), (4.5 if enc == "mover" else 2.5) * s)
        t = [V.location_3d_to_region_2d(region, rv3d, p) for p in piso.flecha(o)]
        a = [V.location_3d_to_region_2d(region, rv3d, p) for p in piso.manija(o)]
        if None not in t and None not in a:
            linea(a, (*c, .75), 2.5 * s)
            sh.bind()
            poli(sh, t, (*c, .85))
            poli(sh, forma(a[1], (9.5 if enc == "girar" else 7.5) * s, 20), (.05, .05, .07, .9))
            poli(sh, forma(a[1], (7.5 if enc == "girar" else 5.5) * s, 20), (1, 1, 1, 1) if enc == "girar" else (*c, 1))


def cartel(sh, q, r, texto, c, ancho, s):
    """Un aro en ese lugar de la pantalla y su texto al lado."""
    aro = forma(q, r, 40)
    linea(aro + aro[:1], (*c, 1), ancho * s)
    blf.size(0, 15 * s)
    w, h = blf.dimensions(0, texto)
    x, y = q.x + r + 8 * s, q.y - 5 * s
    a = bpy.context.area
    if x + w + 7 * s > min([g.x for g in a.regions if g.type == "UI" and g.width > 1] or [1e9]) - bpy.context.region.x or x + w > bpy.context.region.width:
        x = q.x - r - 8 * s - w                 # a la derecha lo taparia el panel
    sh.bind()
    poli(sh, [(x - 7 * s, y - 7 * s), (x + w + 7 * s, y - 7 * s), (x + w + 7 * s, y + h + 6 * s), (x - 7 * s, y + h + 6 * s)], (.05, .05, .07, .85))
    blf.color(0, *c, 1)
    blf.position(0, x, y, 0)
    blf.draw(0, texto)


def dibujar_contacto(region, rv3d, sh, s):
    """Un aro de color y un cartel junto a la mano dicen si agarra, resbala, empuja o atraviesa."""
    if not E.contacto or not E.contacto[0]:
        return
    estado, p, puntas = E.contacto
    texto, c = AVISO[estado]
    q = V.location_3d_to_region_2d(region, rv3d, p)
    if q is None:
        return
    cartel(sh, q, 19 * s, texto, c, 3.5, s)
    sh.bind()
    for x in puntas:
        t = V.location_3d_to_region_2d(region, rv3d, x)
        if t is not None:
            poli(sh, forma(t, 5.5 * s, 12), (.05, .05, .07, .9))
            poli(sh, forma(t, 3.8 * s, 12), (*c, 1))


def refrescar():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


# ---------------------------------------------------------------- acciones
def apagar():
    E.activo = False
    E.elegido = E.sobre = E.jalando = E.contacto = E.blanco = None
    E.cuellos, E.piso = (), False
    if E.dibujo is not None:
        bpy.types.SpaceView3D.draw_handler_remove(E.dibujo, "WINDOW")
        E.dibujo = None


class POSAR_OT_modo(bpy.types.Operator):
    bl_idname = "posar.modo"
    bl_label = "Posar"
    bl_description = "Muestra los puntos para jalar el cuerpo con el mouse. Otro clic termina"

    def execute(self, context):
        if E.activo:
            apagar()
            refrescar()
            return {"FINISHED"}
        arm = buscar_esqueleto(context)
        if arm is None:
            self.report({"WARNING"}, "Primero selecciona tu personaje")
            return {"CANCELLED"}
        falta = puente.huesos_que_faltan(arm)
        if falta:
            self.report({"WARNING"}, "A este esqueleto le faltan huesos: " + ", ".join(falta[:4]))
            return {"CANCELLED"}
        if context.mode not in {"OBJECT", "POSE"}:
            bpy.ops.object.mode_set(mode="OBJECT")
        E.activo, E.arm = True, arm.name
        if not E.finos:
            huesos.poner(True)
        E.vista = context.area.as_pointer() if context.area and context.area.type == "VIEW_3D" else 0
        sc = context.scene
        if sc.pull_to_pose_rival in (None, arm):        # si hay un solo personaje mas, es ese
            o = otros(arm)
            sc.pull_to_pose_rival = o[0] if len(o) == 1 else None
        E.elegido = E.sobre = E.jalando = E.cuadro = E.contacto = None
        pr = context.window_manager.pull_to_pose
        pr.desde, pr.hasta = sc.frame_start, sc.frame_end
        if sc.sync_mode == "NONE":                      # si la compu no llega a 30, saltea cuadros en vez de ir en camara lenta
            sc.sync_mode = "FRAME_DROP"
        E.dibujo = bpy.types.SpaceView3D.draw_handler_add(dibujar, (), "WINDOW", "POST_PIXEL")
        refrescar()
        return {"FINISHED"}


class POSAR_OT_mirar(bpy.types.Operator):
    """Ilumina el punto que esta bajo el mouse"""
    bl_idname = "posar.mirar"
    bl_label = "Mirar puntos"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and not E.jalando and context.region_data is not None

    def invoke(self, context, event):
        b = bajo_mouse(context, (event.mouse_region_x, event.mouse_region_y))
        if b != E.sobre:
            E.sobre = b
            context.area.tag_redraw()
        return {"PASS_THROUGH"}


class POSAR_OT_jalar(bpy.types.Operator):
    """Jala la parte del cuerpo que esta bajo el mouse"""
    bl_idname = "posar.jalar"
    bl_label = "Posar: jalar"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and context.region_data is not None and personaje() is not None

    def invoke(self, context, event):
        arm = personaje()
        xy = Vector((event.mouse_region_x, event.mouse_region_y))
        b = bajo_mouse(context, xy, cuerpo=True)
        if b is None:
            return {"PASS_THROUGH"}
        tipo, dato = b
        if tipo in ("dedo", "piso"):                    # los atienden posar.dedo y posar.piso
            return {"PASS_THROUGH"}
        if tipo == "seguro":
            pr, m = context.window_manager.pull_to_pose, FIJA[dato]
            setattr(pr, m, not getattr(pr, m))
            context.area.tag_redraw()
            return {"CANCELLED"}
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        if muy_pegado(self, context, arm):
            return {"CANCELLED"}
        self.xy0, self.movio, self.eje = xy, False, None
        E.piso = False
        Mi = arm.matrix_world.inverted()
        if tipo == "aro":
            hueso = PUNTOS[E.elegido][0]
            centro, ar = aros(context, arm, context.region, context.region_data)
            self.eje, pts = ar[dato]
            self.centro = V.location_3d_to_region_2d(context.region, context.region_data, centro)
            q = [V.location_3d_to_region_2d(context.region, context.region_data, p) or Vector((1e6, 1e6)) for p in pts]
            i = min(range(48), key=lambda i: (q[i] - xy).length)
            self.tang = q[i + 1] - q[i]
            self.paso = 2 * math.pi / 48
            self.frente = self.eje.dot(context.region_data.view_rotation @ Vector((0, 0, 1)))
            self.total, self.previo = 0.0, xy - self.centro
            local = (0, 0, 0)
            self.eje_arm = np.array((Mi.to_3x3() @ self.eje).normalized())
        elif tipo == "punto":
            E.elegido = dato
            hueso, f = PUNTOS[dato][:2]
            local = (0, f * arm.data.bones[hueso].length, 0)
        else:
            hueso, p = dato
            E.elegido = next((n for n, d in PUNTOS.items() if d[0] == hueso), None)
            local = tuple(arm.pose.bones[hueso].matrix.inverted() @ (Mi @ p))
        if E.cuadro != context.scene.frame_current:
            # asi Ctrl+Z vuelve a este cuadro y no al anterior
            bpy.ops.ed.undo_push(message="Antes de posar")
            E.cuadro = context.scene.frame_current
            arm = personaje()
        self.antes = puente.copia(arm)
        fj, otro = fijos(arm), rival(context)
        if otro and context.window_manager.pull_to_pose.toque == "AGARRA":      # lo que ya tienes agarrado no se suelta al mover el cuerpo
            for l in agarre.que_agarra(arm, otro):
                if hueso[-2:] != "_" + l or hueso[:-2] not in ("hand", "lowerarm", "upperarm", "clavicle"):
                    fj["hand_" + l] = True
        self.a = Arrastre(arm, hueso, local, fj, girar=tipo == "aro", natural=E.natural)
        self.p0 = arm.matrix_world @ Vector(self.a.p0)
        otro, toque = rival(context), context.window_manager.pull_to_pose.toque
        self.choque = self.contacto = None
        if otro and toque == "EMPUJA" and choque.rival_de(otro).hay:
            self.choque = choque.Choque(arm, otro, self.a.e, context.scene.frame_current)
        elif otro and toque != "EMPUJA" and hueso.startswith("hand") and agarre.piel_de(otro).hay:
            self.contacto = agarre.Contacto(arm, otro, self.a, toque)
        E.cuellos = cuellos(context, arm) if hueso.startswith("hand") and tipo != "aro" else ()
        self.mano = {"_l": "IZQ", "_r": "DER"}.get(hueso[-2:], "")
        self.reloj = context.window_manager.event_timer_add(1 / 60, window=context.window)
        self.region, self.area = context.region, context.area
        self.rv3d = context.region_data
        self.ticks, self.ultimo = 0, 0.0
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def pedir(self, arm, xy):
        Mi = arm.matrix_world.inverted()
        if self.eje is None:
            a = V.region_2d_to_location_3d(self.region, self.rv3d, self.xy0, self.p0)
            b = V.region_2d_to_location_3d(self.region, self.rv3d, xy, self.p0)
            destino = self.p0 + (b - a)
            (self.contacto or self.a).mover(destino=Mi @ destino)
            E.jalando = (arm.matrix_world @ Vector(self.a.s.lugar(self.a.j, self.a.local)), destino)
        else:
            if abs(self.frente) > .35:
                v = xy - self.centro
                if v.length > 4:
                    self.total += math.atan2(self.previo.x * v.y - self.previo.y * v.x, self.previo.dot(v)) * (1 if self.frente > 0 else -1)
                    self.previo = v
            else:
                self.total = (xy - self.xy0).dot(self.tang) / max(self.tang.length_squared, 1e-6) * self.paso
            self.a.mover(giro=C.exp_rot(self.eje_arm * self.total) @ self.a.R0)
            E.jalando = (self.p0, self.p0)

    def modal(self, context, event):
        arm = personaje()
        if arm is None:
            return self.cerrar(context, {"CANCELLED"})
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.volver(arm)
            return self.cerrar(context, {"CANCELLED"})
        if event.type in {"MOUSEMOVE", "LEFTMOUSE"}:
            xy = Vector((event.mouse_x - self.region.x, event.mouse_y - self.region.y))
            if (xy - self.xy0).length >= 1.0 or self.movio:
                if event.type == "MOUSEMOVE" or (self.movio and event.value == "RELEASE"):
                    self.movio = True
                    self.ticks = 0
                    E.blanco = self.sobre_cuello(context, xy)
                    self.pedir(arm, xy)
                    self.mostrar(arm)
                    self.ultimo = time.perf_counter()
                    self.area.tag_redraw()
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if not self.movio:
                return self.cerrar(context, {"CANCELLED"})
            if E.blanco:                                # la solto en el cuello: el agarre lo calcula la pista de pelea
                quien, mano = E.blanco, self.mano
                self.volver(arm)
                self.cerrar(context, None)
                bpy.ops.posar.bloque_nuevo("INVOKE_DEFAULT", mano=mano, a_quien=quien)
                return {"CANCELLED"}
            if self.contacto:
                self.contacto.terminar(arm)
            else:
                self.a.terminar()
            n, cuadro = context.window_manager.pull_to_pose.vecinos, context.scene.frame_current
            giro = float(np.linalg.norm(C.log_rot(np.swapaxes(self.a.s.B0, 1, 2) @ self.a.B), axis=1).max())
            lados = fijas.alcance(arm, cuadro, n, giro, crecer=not self.contacto and not (self.choque and self.choque.toco))
            n = min(n, max(lados))
            antes = reparto.preparar(arm, C.CUERPO, cuadro, lados)
            self.mostrar(arm)
            otro = self.otro()
            if otro:
                for _ in range(20):                     # que el rival termine de llegar
                    if self.choque.quieto:
                        break
                    self.choque.vivo(otro, self.a)
                self.choque.anotar(arm, otro, n, context.scene)
            cuerpos, suyas = rival(context), {}
            if cuerpos and self.contacto is None and context.window_manager.pull_to_pose.toque in agarre.CERRAR:
                suyas = agarre.anotar_manos(cuerpos, arm, range(cuadro - n, cuadro + n + 1))
            puente.clavar(arm, cuadro)
            if self.contacto:
                self.contacto.clavar(arm, cuadro)
            reparto.repartir_cuerpo(arm, self.a, antes, cuadro, lados)
            fijas.fijar(arm, cuadro)
            if self.contacto:
                otro, sigue = bpy.data.objects[self.contacto.otro], context.window_manager.pull_to_pose.seguir
                agarro = self.contacto.modo == "AGARRA" and self.contacto.estado == "AGARRA" and sigue > 0
                self.contacto.vecinos(arm, otro, cuadro, min(lados), agarro)
                if agarro:
                    tope = min((f for f in fijas.lista(arm) if f > cuadro), default=cuadro + sigue + 1) - 1
                    fin = max(cuadro, min(cuadro + sigue, tope, max(context.scene.frame_end, cuadro)))
                    r = agarre.sostener(arm, otro, [self.contacto.m.lado], cuadro, cuadro, fin, clavados(arm))
                    if r:
                        self.report({"INFO"}, aviso_agarre(r, cuadro, fin))
                otro = None
            if otro:
                self.choque.soltar(arm, otro, context.window_manager.pull_to_pose.vuelve)
            if suyas:                                   # las manos del otro que lo tenian agarrado van con el
                agarre.seguir_manos(cuerpos, arm, suyas)
                context.scene.frame_set(cuadro)
            x = fijas.muy_rapido(arm, cuadro)
            if x:
                self.report({"INFO"}, "Es un movimiento grande para %d cuadros: queda r\u00e1pido. Con %d se ver\u00eda m\u00e1s suave" % x)
            return self.cerrar(context, {"FINISHED"})
        if event.type == "TIMER" and self.movio and not (self.a.quieto and (self.choque is None or self.choque.quieto) and (self.contacto is None or self.contacto.quieto)) and self.ticks < 40 and time.perf_counter() - self.ultimo > .045:
            self.ticks += 1
            if self.contacto:
                self.contacto.seguir()
            elif not self.a.quieto:
                self.a.seguir()
            self.mostrar(arm)
            if self.eje is None and E.jalando:
                E.jalando = (arm.matrix_world @ Vector(self.a.s.lugar(self.a.j, self.a.local)), E.jalando[1])
            self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def volver(self, arm):
        """Deja a los dos como estaban antes de jalar."""
        puente.restaurar(arm, self.antes)
        otro = self.otro()
        if otro:
            self.choque.cancelar(otro)
        if self.contacto:
            self.contacto.cancelar(arm)

    def sobre_cuello(self, context, xy):
        s, r = esc(context), []
        for x in E.cuellos:
            z = en_pantalla(self.region, self.rv3d, x, s)
            if z and (z[0] - xy).length < z[1]:
                r.append(((z[0] - xy).length, x[0]))
        return min(r)[1] if r else None

    def otro(self):
        return bpy.data.objects.get(self.choque.riv) if self.choque else None

    def mostrar(self, arm):
        puente.escribir(arm, self.a)
        otro = self.otro()
        mano = lambda: arm.matrix_world @ Vector(self.a.e.fk(self.a.t, self.a.B)[1][self.a.j])
        if otro:
            self.choque.vivo(otro, self.a)
            E.contacto = ("EMPUJA" if self.choque.toco else "", mano(), [])
        elif self.contacto:
            self.contacto.mostrar(arm)
            E.contacto = (self.contacto.estado, mano(), [arm.matrix_world @ Vector(x) for x in self.contacto.puntas])

    def cerrar(self, context, r):
        context.window_manager.event_timer_remove(self.reloj)
        E.jalando = E.contacto = E.blanco = None
        E.cuellos = ()
        refrescar()
        return r


class POSAR_OT_piso(bpy.types.Operator):
    """Arrastra el circulo del piso para mover al personaje entero, o la bolita para girarlo. La pose no cambia"""
    bl_idname = "posar.piso"
    bl_label = "Posar: mover entero"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and pista.Calcula.libre() and context.region_data is not None and personaje() is not None

    def invoke(self, context, event):
        xy = Vector((event.mouse_region_x, event.mouse_region_y))
        b = bajo_mouse(context, xy)
        if b is None or b[0] != "piso":
            return {"PASS_THROUGH"}
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        if context.window_manager.pull_to_pose.piso != "TODA" and muy_pegado(self, context, bpy.data.objects[b[1][0]]):
            return {"CANCELLED"}
        E.sobre, E.piso, E.elegido = b, True, None
        self.quien, self.modo = b[1]
        o = bpy.data.objects[self.quien]
        self.region, self.rv3d, self.area = context.region, context.region_data, context.area
        self.antes, self.centro = puente.copia(o), piso.lugar(o)[0]
        self.xy0, self.movio, self.corrido, self.giro = xy, False, Vector((0, 0, 0)), 0.0
        self.p0 = self.en_piso(xy)
        self.previo = self.p0 - self.centro
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def en_piso(self, xy):
        """Donde toca el piso el mouse. Si la camara mira casi de costado, se usa el plano de la pantalla."""
        d = V.region_2d_to_vector_3d(self.region, self.rv3d, xy)
        if abs(d.z) > .12:
            o = V.region_2d_to_origin_3d(self.region, self.rv3d, xy)
            return o + d * ((self.centro.z - o.z) / d.z)
        p = V.region_2d_to_location_3d(self.region, self.rv3d, xy, self.centro)
        return Vector((p.x, p.y, self.centro.z))

    def modal(self, context, event):
        o = bpy.data.objects.get(self.quien)
        if o is None:
            return {"CANCELLED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            puente.restaurar(o, self.antes)
            refrescar()
            return {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            xy = Vector((event.mouse_x - self.region.x, event.mouse_y - self.region.y))
            if self.movio or (xy - self.xy0).length >= 2:
                self.movio = True
                p = self.en_piso(xy)
                if self.modo == "mover":
                    self.corrido = p - self.p0
                elif abs(V.region_2d_to_vector_3d(self.region, self.rv3d, xy).z) > .12:
                    v = p - self.centro
                    if v.length > 1e-3:
                        self.giro += math.atan2(self.previo.x * v.y - self.previo.y * v.x, self.previo.x * v.x + self.previo.y * v.y)
                        self.previo = v
                else:
                    self.giro = (xy.x - self.xy0.x) * .01
                piso.mostrar(o, self.antes, piso.cambio(self.centro, self.corrido, self.giro))
                self.area.tag_redraw()
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if not self.movio:
                refrescar()
                return {"CANCELLED"}
            return self.guardar(context, o)
        return {"RUNNING_MODAL"}

    def guardar(self, context, o):
        sc, pr = context.scene, context.window_manager.pull_to_pose
        toda, c = pr.piso == "TODA", sc.frame_current
        puente.restaurar(o, self.antes)
        bpy.ops.ed.undo_push(message="Antes de mover al personaje")
        E.cuadro = None
        o = bpy.data.objects[self.quien]
        pelea.asentar(sc)                               # lo que se retoco antes queda guardado en la animacion de la que parten los bloques
        if not toda:
            pelea.primera_clave(o, c)
        if not piso.mover(o, self.centro, self.corrido, self.giro, None if toda else c, None if toda else fijas.alcance(o, c, pr.vecinos, crecer=False)):
            piso.mostrar(o, self.antes, piso.cambio(self.centro, self.corrido, self.giro))      # sin animacion: solo cambia de lugar
        else:
            sc.frame_set(c)
            if not toda:
                fijas.fijar(o, c)
        for b in sc.pull_to_pose_pelea:                 # si estaba en un agarre, los dos se vuelven a acomodar
            if o in (b.quien, b.a_quien) and (toda or b.desde - pelea.LLEGA - pr.vecinos <= c <= b.hasta + pelea.SUELTA + pr.vecinos):
                pista._pendiente(b, context)
        refrescar()
        return {"FINISHED"}


class POSAR_OT_dedo(bpy.types.Operator):
    """Jala la punta de un dedo: se dobla, se estira y se abre siguiendo al mouse"""
    bl_idname = "posar.dedo"
    bl_label = "Posar: dedo"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and E.elegido in ("mano_l", "mano_r") and context.region_data is not None and personaje() is not None

    def invoke(self, context, event):
        xy = Vector((event.mouse_region_x, event.mouse_region_y))
        b = bajo_mouse(context, xy)
        if b is None or b[0] != "dedo":
            return {"PASS_THROUGH"}
        if E.cuadro != context.scene.frame_current:
            bpy.ops.ed.undo_push(message="Antes de posar")
            E.cuadro = context.scene.frame_current
        arm = personaje()
        otro = rival(context) if context.window_manager.pull_to_pose.toque in agarre.CERRAR else None
        self.d = agarre.Dedo(arm, *b[1], otro)
        self.region, self.rv3d, self.area = context.region, context.region_data, context.area
        self.movio, E.sobre = False, b
        self.resto = self.ver(arm, self.d.punta()) - xy
        self.xy0 = xy
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def ver(self, arm, p):
        return V.location_3d_to_region_2d(self.region, self.rv3d, arm.matrix_world @ Vector(p))

    def modal(self, context, event):
        arm = personaje()
        if arm is None:
            return {"CANCELLED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.d.cancelar(arm)
            refrescar()
            return {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            xy = Vector((event.mouse_x - self.region.x, event.mouse_y - self.region.y))
            if self.movio or (xy - self.xy0).length >= 1:
                self.movio = True
                self.d.mover(lambda p: self.ver(arm, p), xy + self.resto)
                self.d.mostrar(arm)
                self.area.tag_redraw()
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if not self.movio:
                return {"CANCELLED"}
            giros, cuadro = self.d.giros(), context.scene.frame_current
            n = fijas.alcance(arm, cuadro, context.window_manager.pull_to_pose.vecinos, crecer=False)
            antes = reparto.preparar(arm, list(giros), cuadro, n)
            for h in giros:
                puente.clave_giro(arm.pose.bones[h], cuadro)
            reparto.repartir_giros(arm, giros, antes, cuadro, n)
            refrescar()
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class POSAR_OT_peso(bpy.types.Operator):
    """Hace que el cuerpo se sienta pesado en el tramo: se atrasa al arrancar, se pasa al frenar y se acomoda. Pies apoyados y manos agarradas quedan en su lugar"""
    bl_idname = "posar.peso"
    bl_label = "Posar: dar peso"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and personaje() is not None

    def execute(self, context):
        p, r = context.window_manager.pull_to_pose, context.scene.render
        ini, fin = min(p.desde, p.hasta), max(p.desde, p.hasta)
        if not agarre.cuadros_con_clave(personaje(), "lr", ini, fin):
            self.report({"WARNING"}, "En ese tramo no hay animacion")
            return {"CANCELLED"}
        bpy.ops.ed.undo_push(message="Antes de dar peso")
        arm = personaje()
        n = peso.dar_peso(arm, ini, fin, p.peso / 100, r.fps / r.fps_base, rival(context), clavados(arm))
        context.scene.frame_set(context.scene.frame_current)
        refrescar()
        self.report({"INFO"}, "Listo: le di peso a %d cuadros" % n)
        return {"FINISHED"}


class POSAR_OT_dedos(bpy.types.Operator):
    """Pone los dedos de esa mano asi y guarda la clave en este cuadro"""
    bl_idname = "posar.dedos"
    bl_label = "Posar: dedos"
    bl_options = {"UNDO", "INTERNAL"}
    lado: bpy.props.StringProperty()
    forma: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return E.activo and personaje() is not None

    def execute(self, context):
        arm = personaje()
        if any(n not in arm.data.bones for n in dedos.nombres(self.lado)):
            self.report({"WARNING"}, "A esta mano le faltan huesos de los dedos")
            return {"CANCELLED"}
        cuadro = context.scene.frame_current
        if E.cuadro != cuadro:
            bpy.ops.ed.undo_push(message="Antes de posar")
            E.cuadro = cuadro
            arm = personaje()
        giros, vecinos = dedos.calcular(arm, self.lado, self.forma), fijas.alcance(arm, cuadro, context.window_manager.pull_to_pose.vecinos, crecer=False)
        antes = reparto.preparar(arm, list(giros), cuadro, vecinos)
        for n, q in giros.items():
            puente.poner_giro(arm.pose.bones[n], q)
            puente.clave_giro(arm.pose.bones[n], cuadro)
        reparto.repartir_giros(arm, giros, antes, cuadro, vecinos)
        refrescar()
        return {"FINISHED"}


class POSAR_OT_seguros(bpy.types.Operator):
    """Clavar todo: solo se mueve la parte que jalas (codos y rodillas quedan libres para que pueda doblarse). Soltar todo: nada queda fijo"""
    bl_idname = "posar.seguros"
    bl_label = "Posar: seguros"
    bl_options = {"INTERNAL"}
    poner: bpy.props.BoolProperty()

    @classmethod
    def poll(cls, context):
        return E.activo

    def execute(self, context):
        for m in FIJABLES:
            setattr(context.window_manager.pull_to_pose, m, self.poner and m[:-2] not in ("lowerarm", "calf"))
        return {"FINISHED"}


class POSAR_OT_quitar_empuje(bpy.types.Operator):
    """Quita los empujones y deja la animacion del otro personaje como era"""
    bl_idname = "posar.quitar_empuje"
    bl_label = "Quitar los empujones"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and context.scene.pull_to_pose_rival is not None

    def execute(self, context):
        n = choque.quitar(context.scene.pull_to_pose_rival)
        context.scene.frame_set(context.scene.frame_current)
        self.report({"INFO"}, "Listo: quedo como antes" if n else "No habia empujones")
        refrescar()
        return {"FINISHED"} if n else {"CANCELLED"}


class POSAR_OT_arreglar_manos(bpy.types.Operator):
    """Acomoda las dos manos en todos los cuadros del tramo, para que no atraviesen al otro personaje"""
    bl_idname = "posar.arreglar_manos"
    bl_label = "Posar: arreglar manos"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and rival(context) is not None

    def execute(self, context):
        arm, otro, p, wm = personaje(), rival(context), context.window_manager.pull_to_pose, context.window_manager
        ts = agarre.cuadros_del_tramo(arm, "lr", min(p.desde, p.hasta), max(p.desde, p.hasta))
        if not ts:
            self.report({"WARNING"}, "En ese tramo no hay claves")
            return {"CANCELLED"}
        bpy.ops.ed.undo_push(message="Antes de arreglar las manos")
        arm, otro = personaje(), rival(context)
        hecho = [0]
        wm.progress_begin(0, 2 * len(ts))
        def avisar():
            hecho[0] += 1
            wm.progress_update(hecho[0])
        n = agarre.arreglar(arm, otro, ts, "lr", agarre.CERRAR.get(p.toque, 0.0), avisar, agarre.pesos_del_tramo(arm, "lr", ts))
        wm.progress_end()
        context.scene.frame_set(context.scene.frame_current)
        self.report({"INFO"}, "Listo: acomode las manos en %d cuadros" % n if n else "Las manos no tocaban al otro en ese tramo")
        refrescar()
        return {"FINISHED"}


class POSAR_OT_sostener(bpy.types.Operator):
    """La mano que ahora esta tocando al otro sigue agarrada a esa parte en todo el tramo. Ponte en un cuadro donde el agarre se vea bien"""
    bl_idname = "posar.sostener"
    bl_label = "Posar: mantener agarrado"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and rival(context) is not None

    def execute(self, context):
        p, c = context.window_manager.pull_to_pose, context.scene.frame_current
        ini, fin = min(p.desde, p.hasta), max(p.desde, p.hasta)
        if not ini <= c <= fin:
            self.report({"WARNING"}, "Ponte en un cuadro entre Desde y Hasta, donde la mano este agarrando bien")
            return {"CANCELLED"}
        bpy.ops.ed.undo_push(message="Antes de mantener el agarre")
        arm = personaje()
        r = agarre.sostener(arm, rival(context), "lr", c, ini, fin, clavados(arm))
        context.scene.frame_set(c)
        refrescar()
        if r is None:
            self.report({"WARNING"}, "En este cuadro ninguna mano esta tocando al otro")
            return {"CANCELLED"}
        self.report({"INFO"}, aviso_agarre(r, ini, fin))
        return {"FINISHED"}


class POSAR_OT_limpiar(bpy.types.Operator):
    """Borra las claves de este personaje dentro del tramo. Quedan la pose del principio, la del final y la de este cuadro, para posar tranquilo entre ellas"""
    bl_idname = "posar.limpiar"
    bl_label = "Posar: limpiar claves"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return E.activo and personaje() is not None

    def execute(self, context):
        p, c = context.window_manager.pull_to_pose, context.scene.frame_current
        ini, fin = min(p.desde, p.hasta), max(p.desde, p.hasta)
        bpy.ops.ed.undo_push(message="Antes de limpiar claves")
        n = agarre.limpiar(personaje(), ini, fin, [c] if ini < c < fin else [])
        context.scene.frame_set(c)
        refrescar()
        self.report({"INFO"}, "Limpie %d cuadros con clave entre el %d y el %d" % (n, ini, fin) if n else "En ese tramo no habia claves para limpiar")
        return {"FINISHED"}


class POSAR_OT_tramo_aqui(bpy.types.Operator):
    """Usa el cuadro en el que estas"""
    bl_idname = "posar.tramo_aqui"
    bl_label = "Usar este cuadro"
    bl_options = {"INTERNAL"}
    cual: bpy.props.StringProperty()

    def execute(self, context):
        setattr(context.window_manager.pull_to_pose, self.cual, context.scene.frame_current)
        return {"FINISHED"}


# ---------------------------------------------------------------- panel
def al_cambiar(self, context):
    refrescar()


def cambiar_huesos(self, si):
    E.finos = not si
    huesos.poner(si)
    refrescar()


class PosarAjustes(bpy.types.PropertyGroup):
    hand_l: bpy.props.BoolProperty(name="Mano izq.", default=False, update=al_cambiar)
    hand_r: bpy.props.BoolProperty(name="Mano der.", default=False, update=al_cambiar)
    foot_l: bpy.props.BoolProperty(name="Pie izq.", default=True, update=al_cambiar)
    foot_r: bpy.props.BoolProperty(name="Pie der.", default=True, update=al_cambiar)
    head: bpy.props.BoolProperty(name="Cabeza", default=False, update=al_cambiar)
    spine_05: bpy.props.BoolProperty(name="Pecho", default=False, update=al_cambiar)
    pelvis: bpy.props.BoolProperty(name="Cadera", default=False, update=al_cambiar)
    upperarm_l: bpy.props.BoolProperty(name="Hombro izq.", default=False, update=al_cambiar)
    upperarm_r: bpy.props.BoolProperty(name="Hombro der.", default=False, update=al_cambiar)
    lowerarm_l: bpy.props.BoolProperty(name="Codo izq.", default=False, update=al_cambiar)
    lowerarm_r: bpy.props.BoolProperty(name="Codo der.", default=False, update=al_cambiar)
    calf_l: bpy.props.BoolProperty(name="Rodilla izq.", default=False, update=al_cambiar)
    calf_r: bpy.props.BoolProperty(name="Rodilla der.", default=False, update=al_cambiar)
    vecinos: bpy.props.IntProperty(
        name="Cuadros a cada lado", default=5, min=0, max=60,
        description="Reparte cada arreglo en las claves vecinas, cada vez mas suave, para que no se note un salto. "
                    "En 0 cambia solo el cuadro actual")
    separacion: bpy.props.IntProperty(
        name="Cuadros entre poses", default=6, min=1, max=60, update=al_cambiar,
        description="Lo m\u00ednimo que tiene que haber entre dos poses hechas a mano, para que el movimiento no salga demasiado r\u00e1pido. "
                    "En 1 se puede posar en cualquier cuadro")
    toque: bpy.props.EnumProperty(
        name="Al tocar al otro", default="EMPUJA", update=al_cambiar,
        items=(("EMPUJA", "Empuja", "Lo que jalas empuja al otro personaje y le guarda sus propias claves"),
               ("RESBALA", "Resbala", "La mano no entra en el otro: pasa por encima de su piel"),
               ("AGARRA", "Agarra", "La mano se apoya en el otro y cierra los dedos hasta tocarlo"),
               ("PASA", "Atraviesa", "No choca con nada, pero te avisa cuando la mano esta adentro")))
    piso: bpy.props.EnumProperty(
        name="El c\u00edrculo del piso mueve", default="TODA", update=al_cambiar,
        items=(("TODA", "Toda la animaci\u00f3n", "Cambia de lugar al personaje en todos los cuadros"),
               ("CUADRO", "Este cuadro", "Lo mueve solo aqui, para que avance o gire de un cuadro a otro")))
    huesos: bpy.props.BoolProperty(
        name="Huesos anchos", get=lambda self: huesos.anchos(), set=cambiar_huesos,
        description="Muestra los huesos anchos en vez de delgados, para verlos y elegirlos f\u00e1cil. Pasan igual a UEFN")
    iman: bpy.props.BoolProperty(
        name="Agarrar al soltar en el cuello", default=True,
        description="Si llevas una mano al cuello del otro y la sueltas ahi, lo agarra sola y el otro reacciona")
    seguir: bpy.props.IntProperty(
        name="Sigue agarrado (cuadros)", default=10, min=0, max=500,
        description="Despues de agarrar, la mano queda pegada a esa parte del otro durante estos cuadros, aunque ya haya claves. En 0 agarra solo en este cuadro")
    peso: bpy.props.IntProperty(
        name="Peso", default=100, min=10, max=250, subtype="PERCENTAGE",
        description="Cuanto pesa el cuerpo: con mas peso tarda mas en arrancar y en frenar")
    desde: bpy.props.IntProperty(name="Desde", default=0, description="Primer cuadro que se arregla")
    hasta: bpy.props.IntProperty(name="Hasta", default=100, description="Ultimo cuadro que se arregla")
    vuelve: bpy.props.IntProperty(
        name="Vuelve en (cuadros)", default=14, min=2, max=120,
        description="Cuanto tarda el otro en volver a su animacion despues del golpe")


def que_sigue(context, yo):
    """Una linea que dice que hacer ahora."""
    if yo is None:
        return "Haz clic en tu personaje"
    if puente.huesos_que_faltan(yo):
        return "Este esqueleto no sirve para posar"
    if not E.activo:
        return "Aprieta Posar para mover el cuerpo"
    if E.elegido in ("mano_l", "mano_r"):
        el = pista.contra(context, yo)
        return "Ll\u00e9vala al cuello del otro" if el and pista.cubierto(context.scene, yo, el) is None else "Jala los puntos de los dedos"
    if E.piso:
        return "C\u00edrculo: mover. Bolita: girar"
    return "Jala una mano, un pie o el cuerpo"


class POSAR_PT_panel(bpy.types.Panel):
    bl_label = "Pull to Pose"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Posar"

    def draw(self, context):
        c, sc, p = self.layout.column(), context.scene, context.window_manager.pull_to_pose
        calcula = pista.V.avance is not None
        yo = personaje() or buscar_esqueleto(context)
        if calcula:
            c.progress(factor=pista.V.avance, text="Calculando  %d%%   (Esc cancela)" % (100 * pista.V.avance))
        else:
            c.label(text=que_sigue(context, yo), icon="INFO")
        f = c.row()
        f.enabled = not calcula
        f.scale_y = 2
        f.operator("posar.modo", text="Terminar" if E.activo else "Posar", icon="CHECKMARK" if E.activo else "ARMATURE_DATA", depress=E.activo)
        if yo and not puente.huesos_que_faltan(yo):
            c.prop(p, "huesos", icon="BONE_DATA", toggle=True)
        if not calcula:
            fijas.panel(c, context, yo)
            salto.panel(c, context, yo)
        if E.activo and E.elegido in ("mano_l", "mano_r"):
            lado = E.elegido[-1]
            k = c.column(align=True)
            k.enabled = not calcula
            k.label(text="Mano derecha:" if lado == "r" else "Mano izquierda:")
            f = k.row(align=True)
            for forma, nombre in (("PUNO", "Pu\u00f1o"), ("ABIERTA", "Abierta"), ("RELAJADA", "Relajada")):
                o = f.operator("posar.dedos", text=nombre)
                o.lado, o.forma = lado, forma
        if E.activo and E.piso:
            k = c.column(align=True)
            k.enabled = not calcula
            k.label(text="El c\u00edrculo del piso mueve:")
            k.row(align=True).prop(p, "piso", expand=True)
        c.separator()
        if yo:
            el, hay = pista.contra(context, yo), [o for o in otros(yo) if not puente.huesos_que_faltan(o)]
            if len(hay) > 1 or hay and el is None:
                c.prop(sc, "pull_to_pose_rival", text="Contra")
            elif el:
                c.label(text="%s contra %s" % (yo.name, el.name))
        pista.panel(c, context, yo)
        if E.activo:
            c.separator()
            t, k = c.panel("posar_mas", default_closed=True)
            t.label(text="M\u00e1s opciones")
            if k:
                k.enabled = not calcula
                self.mas(k, context, p)
        if yo:
            c.separator()
            k = c.column()
            k.enabled = not calcula
            uefn.panel(k, context)

    def mas(self, c, context, p):
        t, k = c.panel("posar_toque", default_closed=True)
        t.label(text="Al tocar al otro")
        if k:
            k.prop(p, "iman")
            g = k.grid_flow(columns=2, row_major=True, even_columns=True, align=True)
            g.prop(p, "toque", expand=True)
            if p.toque == "EMPUJA":
                k.prop(p, "vuelve")
                k.operator("posar.quitar_empuje")
            elif p.toque == "AGARRA":
                k.prop(p, "seguir")
        t, k = c.panel("posar_fijas", default_closed=True)
        t.label(text="Partes fijas")
        if k:
            f = k.row(align=True)
            f.operator("posar.seguros", text="Clavar todo").poner = True
            f.operator("posar.seguros", text="Soltar todo").poner = False
            k = k.column(align=True)
            f = k.row(align=True)
            for m in ("head", "spine_05", "pelvis"):
                f.prop(p, m, toggle=True)
            for m in ("upperarm", "lowerarm", "hand", "calf", "foot"):
                f = k.row(align=True)
                for lado in ("_r", "_l"):
                    f.prop(p, m + lado, toggle=True)
        t, k = c.panel("posar_tramo", default_closed=True)
        t.label(text="Arreglar varios cuadros")
        if k:
            k.prop(p, "separacion")
            k.prop(p, "vecinos", text="Suavizar a cada lado")
            f = k.row(align=True)
            for x in ("desde", "hasta"):
                f.prop(p, x)
                f.operator("posar.tramo_aqui", text="", icon="EYEDROPPER").cual = x
            k = k.column(align=True)
            if p.toque == "AGARRA":
                k.operator("posar.sostener", text="Mantener agarrado")
            if p.toque in agarre.CERRAR:
                k.operator("posar.arreglar_manos", text="Acomodar las manos" if p.toque == "AGARRA" else "No atravesar")
            k.operator("posar.limpiar", text="Limpiar claves")
            f = k.row(align=True)
            f.operator("posar.peso", text="Dar peso")
            f.prop(p, "peso", text="")


@persistent
def al_abrir(*_):
    apagar()


CLASES = (PosarAjustes, POSAR_OT_modo, POSAR_OT_mirar, POSAR_OT_jalar, POSAR_OT_dedo, POSAR_OT_piso, POSAR_OT_peso, POSAR_OT_dedos, POSAR_OT_seguros, POSAR_OT_quitar_empuje, POSAR_OT_arreglar_manos, POSAR_OT_sostener, POSAR_OT_limpiar, POSAR_OT_tramo_aqui, salto.POSAR_OT_suavizar, POSAR_PT_panel)
TECLAS = []


def register():
    try:
        E.natural = Natural(fuerza=.6)
    except Exception as ex:                     # sin el modelo sigue andando el calculo de cuerpo entero
        E.natural = None
        print("Pull to Pose: no se pudo cargar el modelo:", ex)
    for c in CLASES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.pull_to_pose = bpy.props.PointerProperty(type=PosarAjustes)
    bpy.types.Scene.pull_to_pose_rival = bpy.props.PointerProperty(
        type=bpy.types.Object, name="Otro personaje", description="A quien empuja tu personaje",
        poll=lambda s, o: o.type == "ARMATURE" and o.name != E.arm)
    pista.register()
    uefn.register()
    fijas.register()
    bpy.app.handlers.load_pre.append(al_abrir)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        for nombre in ("Object Mode", "Pose"):
            km = kc.keymaps.new(name=nombre, space_type="EMPTY")
            TECLAS.append((km, km.keymap_items.new("posar.jalar", "LEFTMOUSE", "PRESS", head=True)))
            TECLAS.append((km, km.keymap_items.new("posar.dedo", "LEFTMOUSE", "PRESS", head=True)))
            TECLAS.append((km, km.keymap_items.new("posar.piso", "LEFTMOUSE", "PRESS", head=True)))
            TECLAS.append((km, km.keymap_items.new("posar.mirar", "MOUSEMOVE", "ANY", any=True, head=True)))


def unregister():
    apagar()
    fijas.unregister()
    uefn.unregister()
    pista.unregister()
    for km, k in TECLAS:
        km.keymap_items.remove(k)
    TECLAS.clear()
    if al_abrir in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(al_abrir)
    del bpy.types.WindowManager.pull_to_pose
    del bpy.types.Scene.pull_to_pose_rival
    for c in reversed(CLASES):
        bpy.utils.unregister_class(c)
