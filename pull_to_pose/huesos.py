"""Huesos anchos: se dibujan encima de los dos personajes y de ellos tambien se puede jalar. Es solo un dibujo: no cambia el esqueleto ni lo que pasa a UEFN."""
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from . import puente

# (hueso que se jala, de donde sale, hasta donde llega, ancho en partes del largo). Sin destino: hasta la punta del hueso
TRAMOS = [("pelvis", "pelvis", "spine_03", .24), ("spine_03", "spine_03", "spine_05", .26), ("spine_05", "spine_05", "neck_01", .3), ("neck_01", "neck_01", "head", .22), ("head", "head", None, .3)]
for _l in ("_l", "_r"):
    TRAMOS += [("clavicle" + _l, "spine_05", "upperarm" + _l, .12), ("upperarm" + _l, "upperarm" + _l, "lowerarm" + _l, .16), ("lowerarm" + _l, "lowerarm" + _l, "hand" + _l, .15), ("hand" + _l, "hand" + _l, "middle_01" + _l, .28),
               ("pelvis", "pelvis", "thigh" + _l, .2), ("thigh" + _l, "thigh" + _l, "calf" + _l, .15), ("calf" + _l, "calf" + _l, "foot" + _l, .14), ("foot" + _l, "foot" + _l, "ball" + _l, .24)]
CARAS = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4)])
MIO, OTRO, ENCIMA = (.9, .91, .95), (1, .72, .42), (.35, 1, .5)
LUZ = np.array((.35, .55, .76))


def _formas(arm):
    """[(hueso, 6 puntas en el mundo)]: una punta, el anillo ancho cerca del principio y la otra punta."""
    pb, M, r = arm.pose.bones, arm.matrix_world, []
    for h, a, b, ancho in TRAMOS:
        if h not in pb or a not in pb or b is not None and b not in pb:
            continue
        p, q = M @ pb[a].head, M @ (pb[b].head if b else pb[a].tail)
        d = q - p
        if d.length < 1e-4:
            continue
        x = M.to_3x3() @ pb[a].x_axis
        x = x - d * (x.dot(d) / d.length_squared)
        x = (x if x.length > 1e-4 else d.orthogonal()).normalized()
        y, w, c = d.normalized().cross(x), ancho * d.length, p + d * .16
        r.append((h, np.array([p, c + x * w, c + y * w, c - x * w, c - y * w, q])))
    return r


def _pantalla(region, rv3d, P):
    """Puntos del mundo a pixeles, y cuan lejos estan. None si alguno queda detras de la camara."""
    v = np.c_[P, np.ones(len(P))] @ np.array(rv3d.perspective_matrix).T
    if v[:, 3].min() < 1e-3:
        return None
    n = v[:, :3] / v[:, 3:]
    return np.c_[(n[:, 0] + 1) * region.width / 2, (n[:, 1] + 1) * region.height / 2], n[:, 2]


def dibujar(region, rv3d, arm, otros, sobre=None):
    """sobre: el hueso de arm que esta bajo el mouse; se ilumina."""
    ver, V = [], np.array(rv3d.view_matrix)[:3, :3]
    for o in (arm, *otros):
        for h, P in _formas(o):
            z = _pantalla(region, rv3d, P)
            if z is None:
                continue
            q, hondo = z
            color = OTRO if o != arm else ENCIMA if h == sobre else MIO
            t = q[CARAS]
            u, w = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            N = np.cross(P[CARAS[:, 1]] - P[CARAS[:, 0]], P[CARAS[:, 2]] - P[CARAS[:, 0]])
            afuera = np.sign(((P[CARAS].mean(1) - P.mean(0)) * N).sum(1))
            N = (N * afuera[:, None]) @ V.T
            N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
            for i in np.nonzero((u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) * afuera > 0)[0]:       # solo las caras que miran a la camara
                ver.append((hondo.mean(), t[i], np.array(color) * (.35 + .65 * max(0, float(N[i] @ LUZ)))))
    if not ver:
        return
    ver.sort(key=lambda x: -x[0])                           # primero los de atras
    sh = gpu.shader.from_builtin("SMOOTH_COLOR")
    pos = np.concatenate([x[1] for x in ver]).astype(np.float32)
    col = np.repeat(np.array([(*x[2], .8) for x in ver], np.float32), 3, 0)
    sh.bind()
    batch_for_shader(sh, "TRIS", {"pos": np.c_[pos, np.zeros(len(pos), np.float32)], "color": col}).draw(sh)


def bajo_mouse(region, rv3d, arm, xy, cerca=0):
    """(hueso, punto en el mundo) del hueso ancho de este personaje que esta bajo el mouse; gana el de adelante. cerca: pixeles de mas, si no hay ninguno justo debajo."""
    m, mejor = np.array(xy, float), None
    for h, P in _formas(arm):
        z = _pantalla(region, rv3d, P)
        if z is None:
            continue
        q, hondo = z
        t = q[CARAS]
        e = np.roll(t, -1, 1) - t
        s = e[..., 0] * (m[1] - t[..., 1]) - e[..., 1] * (m[0] - t[..., 0])
        ab = q[5] - q[0]                                    # el lugar sobre el eje del hueso mas cerca del mouse
        u = float(np.clip((m - q[0]) @ ab / max(ab @ ab, 1e-6), 0, 1))
        lejos = np.linalg.norm(q[0] + ab * u - m)
        if (np.all(s >= 0, 1) | np.all(s <= 0, 1)).any():
            orden = 0, hondo.mean()
        elif lejos < cerca:
            orden = 1, lejos
        else:
            continue
        if mejor is None or orden < mejor[0]:
            mejor = orden, h, Vector(P[0] + (P[5] - P[0]) * u)
    return mejor and mejor[1:]


# ---------------------------------------------------------------- los huesos de Blender
def _personajes():
    return [o for o in bpy.context.scene.objects if o.type == "ARMATURE" and not puente.huesos_que_faltan(o)]


def anchos():
    """Si Blender muestra anchos los huesos de los personajes. Se guarda con la escena; no cambia el largo, el nombre ni el giro de nada."""
    return any(o.data.display_type == "OCTAHEDRAL" for o in _personajes())


def poner(si):
    for o in _personajes():
        if o.data.is_editable:
            o.data.display_type = "OCTAHEDRAL" if si else "STICK"
