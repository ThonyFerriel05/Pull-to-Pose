"""Pasa la pose entre Blender y el calculo. No guarda referencias a datos de Blender."""
import numpy as np
from mathutils import Euler, Matrix, Quaternion
from . import cuerpo as C

LOCAL = {}          # memoria de esqueletos: clave -> Esqueleto


def huesos_que_faltan(arm):
    return [b for b in C.CUERPO if b not in arm.data.bones]


def esqueleto(arm):
    b = arm.data.bones
    clave = (arm.data.name, len(b), tuple(round(v, 5) for n in ("head", "hand_l", "foot_r") for v in b[n].head_local))
    e = LOCAL.get(clave)
    if e is None:
        padres = {}
        for n in C.CUERPO[1:]:
            p = b[n].parent
            while p and p.name not in C.CUERPO:
                p = p.parent
            padres[n] = p.name if p else "pelvis"
        e = C.Esqueleto({n: tuple(b[n].head_local) for n in C.CUERPO}, {n: tuple(b[n].tail_local) for n in C.CUERPO},
                        {n: np.array(b[n].matrix_local.to_3x3()) for n in C.CUERPO}, padres)
        if len(LOCAL) > 3:
            LOCAL.clear()
        LOCAL[clave] = e
    return e


def quat_de(pb):
    m = pb.rotation_mode
    if m == "QUATERNION":
        return pb.rotation_quaternion.copy()
    if m == "AXIS_ANGLE":
        a = pb.rotation_axis_angle
        return Quaternion(a[1:], a[0])
    return pb.rotation_euler.to_quaternion()


def ancestros(arm):
    """Huesos que estan por encima de la cadera (root y parecidos), del primero al ultimo."""
    r, b = [], arm.data.bones["pelvis"].parent
    while b:
        r.insert(0, b.name)
        b = b.parent
    return r


def giro_en(p, c):
    """Giro de unos canales ya leidos."""
    if p.rotation_mode == "QUATERNION":
        return Quaternion(c["rotation_quaternion"]).normalized()
    if p.rotation_mode == "AXIS_ANGLE":
        a = c["rotation_axis_angle"]
        return Quaternion(a[1:], a[0])
    return Euler(c["rotation_euler"], p.rotation_mode).to_quaternion()


def raiz(arm, v=None):
    """Cuanto movieron a la cadera los huesos que tiene por encima: (giro, lugar). v: canales leidos de otro cuadro."""
    M, antes = Matrix(), Matrix()
    for n in ancestros(arm):
        p, rest = arm.pose.bones[n], arm.data.bones[n].matrix_local
        if v is not None and n in v:
            q, loc = giro_en(p, v[n]), v[n]["location"]
        else:
            q, loc = quat_de(p), p.location
        M = M @ antes.inverted() @ rest @ Matrix.LocRotScale(loc, q, None)
        antes = rest
    D = np.array(M @ antes.inverted())
    return D[:3, :3], D[:3, 3]


def armar(e, loc, B, D):
    """De los canales a la pose que usa el calculo."""
    Ra, pa = D
    B = np.array(B, float)
    B[0] = e.R0[0].T @ Ra @ e.R0[0] @ B[0]
    return Ra @ (e.H0[0] + e.R0[0] @ np.array(loc, float)) + pa, B


def desarmar(e, t, B, D):
    """Al reves: posicion de la cadera y giros, tal como van en los canales."""
    Ra, pa = D
    B = np.array(B, float)
    B[0] = e.R0[0].T @ Ra.T @ e.R0[0] @ B[0]
    return e.R0[0].T @ (Ra.T @ (t - pa) - e.H0[0]), B


def leer(arm, e, D=None):
    pb = arm.pose.bones
    q = np.array([quat_de(pb[n]) for n in e.nombres])
    return armar(e, pb["pelvis"].location, C.quat_mat(q), raiz(arm) if D is None else D)


def copia(arm):
    """Copia exacta de los canales, para poder cancelar sin perder ni un decimal."""
    r = {}
    for n in C.CUERPO:
        p = arm.pose.bones[n]
        r[n] = (tuple(p.rotation_quaternion), tuple(p.rotation_euler), tuple(p.rotation_axis_angle), tuple(p.location))
    return r


def restaurar(arm, c):
    for n, (q, eu, aa, l) in c.items():
        p = arm.pose.bones[n]
        p.rotation_quaternion, p.rotation_euler, p.rotation_axis_angle, p.location = q, eu, aa, l


def escribir(arm, a):
    """Pone en el personaje la pose que muestra el arrastre a."""
    e, sol, B, t = a.e, a.s, a.B, a.t
    pb = arm.pose.bones
    loc, propios = desarmar(e, t, B, raiz(arm))
    qs = C.mat_quat(propios)
    igual = np.abs(B - sol.B0).reshape(e.n, -1).max(1) < 1e-7
    for j, n in enumerate(e.nombres):
        if igual[j]:
            continue
        poner_giro(pb[n], Quaternion(qs[j]))
    if np.abs(t - sol.t0).max() > 1e-8:
        pb["pelvis"].location = loc


def poner_giro(p, q):
    if p.rotation_mode == "QUATERNION":
        q = q.copy()
        if q.dot(p.rotation_quaternion) < 0:
            q.negate()                              # mismo signo: la curva no da la vuelta larga
        p.rotation_quaternion = q
    elif p.rotation_mode == "AXIS_ANGLE":
        eje, a = q.to_axis_angle()
        p.rotation_axis_angle = (a, *eje)
    else:
        p.rotation_euler = q.to_euler(p.rotation_mode, p.rotation_euler)


def clave_giro(p, cuadro):
    canal = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(p.rotation_mode, "rotation_euler")
    p.keyframe_insert(canal, frame=cuadro, group=p.name)


def clavar(arm, cuadro):
    """Claves normales: giro en los huesos del cuerpo y posicion solo en la cadera."""
    for n in C.CUERPO:
        clave_giro(arm.pose.bones[n], cuadro)
    arm.pose.bones["pelvis"].keyframe_insert("location", frame=cuadro, group="pelvis")
