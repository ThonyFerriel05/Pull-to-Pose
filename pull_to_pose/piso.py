"""El circulo en el piso: mueve y gira a un personaje entero sin tocar su pose. No agrega huesos: cambia la raiz si ya esta animada, y si no la cadera."""
import math
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from . import cuerpo as C, puente, reparto, pelea

RADIO, MANIJA = .42, 1.6                # radio del circulo en metros (para un cuerpo de talla normal) y a cuantos radios va la bolita de girar


def _escala(arm):
    return abs(arm.matrix_world.determinant()) ** (1 / 3)


def lugar(arm):
    """(centro en el piso, radio, hacia donde mira) en el mundo."""
    M, pb = arm.matrix_world, arm.pose.bones
    p = M @ pb["pelvis"].head
    izq = M @ pb["thigh_l"].head - M @ pb["thigh_r"].head
    f = Vector((izq.y, -izq.x, 0))
    f = f.normalized() if f.length > 1e-5 else Vector((0, -1, 0))
    return Vector((p.x, p.y, M.translation.z)), RADIO * puente.esqueleto(arm).talla * _escala(arm), f


def aro(arm, n=48):
    c, r, _f = lugar(arm)
    return [c + Vector((math.cos(a) * r, math.sin(a) * r, 0)) for a in np.linspace(0, 2 * math.pi, n + 1)]


def flecha(arm):
    """Triangulo que muestra hacia donde mira."""
    c, r, f = lugar(arm)
    k = Vector((-f.y, f.x, 0))
    return [c + f * r * 1.22, c + f * r + k * r * .17, c + f * r - k * r * .17]


def manija(arm):
    """(donde sale del circulo, donde esta la bolita) para girar. Va en la espalda: adelante la taparia el otro cuerpo."""
    c, r, f = lugar(arm)
    return c - f * r, c - f * r * MANIJA


def cambio(centro, corrido, giro):
    """Movimiento de todo el cuerpo en el mundo: gira sobre el centro y despues se corre por el piso."""
    return Matrix.Translation(corrido) @ Matrix.Translation(centro) @ Matrix.Rotation(giro, 4, "Z") @ Matrix.Translation(-centro)


def _en_esqueleto(arm, X):
    """El mismo movimiento visto desde el esqueleto: (giro, corrido)."""
    m = np.array(arm.matrix_world.inverted() @ X @ arm.matrix_world)
    return m[:3, :3] / np.cbrt(np.linalg.det(m[:3, :3])), m[:3, 3]


def _mapa(R0, H0, D, X):
    """Como cambian los canales de un hueso (R0, H0: su reposo): giro' = Q * giro y lugar' = A @ lugar + b. D: lo que ya mueven los de arriba."""
    (Ra, pa), (Rx, px) = D, X
    A = R0.T @ Ra.T @ Rx @ Ra @ R0
    b = R0.T @ (Ra.T @ (Rx @ (Ra @ H0 + pa) + px - pa) - H0)
    return Quaternion(C.mat_quat(A[None])[0]), A, b


def mostrar(arm, antes, X):
    """Pone en la pose de ahora el movimiento X, partiendo de los canales que devolvio puente.copia."""
    puente.restaurar(arm, antes)
    p = arm.pose.bones["pelvis"]
    e = puente.esqueleto(arm)
    Q, A, b = _mapa(e.R0[0], e.H0[0], puente.raiz(arm), _en_esqueleto(arm, X))
    loc = A @ np.array(p.location) + b
    puente.poner_giro(p, Q @ puente.quat_de(p))
    p.location = loc


def _canal(p):
    return {"QUATERNION": ("rotation_quaternion", 4), "AXIS_ANGLE": ("rotation_axis_angle", 4)}.get(p.rotation_mode, ("rotation_euler", 3))


def _parcial(centro, corrido, giro, w):
    return cambio(centro, corrido * w, giro * w)


def _cual(arm, bolsa):
    """El hueso que se lleva el movimiento: la raiz si ya esta animada; si no hay raiz o esta quieta, la cadera."""
    for h in puente.ancestros(arm):
        for (r, _i), f in pelea._curvas(bolsa).items():
            if pelea._hueso_de(r) == h:
                y = pelea._leer_claves(f)[1]["co"][1::2]
                if len(y) > 1 and float(np.ptp(y)) > 1e-4:
                    return puente.ancestros(arm)[0]
    return "pelvis"


def _mover_curvas(arm, bolsa, hueso, mov, cuadro, vecinos):
    """Aplica el movimiento a las claves de ese hueso en esa bolsa. cuadro None: a todas; si no, a ese cuadro y, cada vez menos, a los vecinos."""
    p, m = arm.pose.bones[hueso], np.array(arm.data.bones[hueso].matrix_local)
    canal, n = _canal(p)
    cv = pelea._curvas(bolsa)
    ruta = 'pose.bones["%s"].' % hueso
    tiene = {k: f for k, f in cv.items() if k[0] in (ruta + canal, ruta + "location")}
    claves = sorted({round(float(t), 3) for f in tiene.values() for t in pelea._leer_claves(f)[1]["co"][::2]})
    if cuadro is None:
        pesos = {t: 1.0 for t in claves}
    else:
        pesos = {t: reparto.peso(t - cuadro, vecinos) for t in claves if vecinos and .01 < abs(t - cuadro) < reparto.lado(t - cuadro, vecinos) + .99}
        pesos[float(cuadro)] = 1.0
    huesos = ["pelvis", *puente.ancestros(arm)]
    fija = np.eye(3), np.zeros(3)
    por_hueso = {}
    for (r, i), f in cv.items():
        h = pelea._hueso_de(r)
        if h in huesos:
            por_hueso.setdefault(h, {}).setdefault(r.rsplit(".", 1)[1], {})[i] = f
    nuevo, giro_ant, gira = {}, None, cuadro is None and abs(mov[2]) > 1e-4
    for t in sorted(pesos):
        v = reparto.valores(arm, por_hueso, huesos, t)
        Q, A, b = _mapa(m[:3, :3], m[:3, 3], puente.raiz(arm, v) if hueso == "pelvis" else fija, _en_esqueleto(arm, _parcial(*mov, pesos[t])))
        g = v[hueso]
        q = Q @ puente.giro_en(p, g)
        if canal == "rotation_quaternion":
            if cuadro is not None and q.dot(Quaternion(g[canal])) < 0:
                q.negate()                              # mismo signo que la clave de antes: no da la vuelta larga
            x = list(q)
        elif canal == "rotation_axis_angle":
            eje, a = q.to_axis_angle()
            x = [a, *eje]
        else:
            giro_ant = q.to_euler(p.rotation_mode, giro_ant) if giro_ant else q.to_euler(p.rotation_mode)
            x = list(giro_ant)
        w, i, j, k = Q
        L = np.array([[w, -i, -j, -k], [i, w, -k, j], [j, k, w, -i], [k, -j, i, w]]) if canal == "rotation_quaternion" else None
        nuevo[t] = (x, list(A @ np.array(g["location"]) + b), L, A)
    for r, cuantos, k in ((canal, n, 0), ("location", 3, 1)):
        fs = [cv.get((ruta + r, i)) or bolsa.fcurves.new(ruta + r, index=i, group_name=hueso) for i in range(cuantos)]
        for t, x in nuevo.items():
            cs = [next((c for c in f.keyframe_points if abs(c.co.x - t) < .01), None) for f in fs]
            lin = x[k + 2]
            if lin is not None and None not in cs:      # la curva entre claves gira junto con el cuerpo
                asas = [lin @ np.array([getattr(c, h).y - c.co.y for c in cs]) for h in ("handle_left", "handle_right")]
            else:
                asas = None
            for i, (f, c) in enumerate(zip(fs, cs)):
                y = float(x[k][i])
                if c is None:
                    f.keyframe_points.insert(t, y, options={"FAST"})
                    continue
                if asas and gira:                       # las asas automaticas no giran parejo: se dejan como quedaron
                    for h in ("handle_left_type", "handle_right_type"):
                        if getattr(c, h) in {"AUTO", "AUTO_CLAMPED"}:
                            setattr(c, h, "ALIGNED")
                a, b = (asas[0][i], asas[1][i]) if asas else (c.handle_left.y - c.co.y, c.handle_right.y - c.co.y)
                c.co.y, c.handle_left.y, c.handle_right.y = y, y + a, y + b
        for f in fs:
            f.update()


def mover(arm, centro, corrido, giro, cuadro=None, vecinos=0):
    """Mueve la animacion guardada. Si hay bloques de pelea, mueve tambien la animacion de la que parten."""
    ac, ident = pelea._viva(arm)
    if ac is None:
        return False
    hueso = _cual(arm, pelea._bolsa(ac, ident))
    for a in (ac, *(x for x in pelea._guardadas(arm) if x)):
        bolsa = pelea._bolsa(a, ident)
        if bolsa is not None:
            _mover_curvas(arm, bolsa, hueso, (centro, corrido, giro), cuadro, vecinos)
    return True
