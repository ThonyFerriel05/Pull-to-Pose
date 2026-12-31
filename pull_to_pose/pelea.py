"""Pelea: bloques que unen a dos personajes. Cada bloque dice que pasa entre los dos, y de ahi salen las claves de ambos.

La animacion que ya habia queda guardada aparte ("base") y los bloques se calculan siempre desde ella. Por eso un bloque se
puede mover, alargar o borrar sin que se acumulen cambios. Lo que se retoca a mano despues se reconoce al volver a calcular:
los cambios del cuerpo pasan a la base, y los de la mano que agarra pasan a ser la forma del agarre.
"""
import hashlib
import json
import math
import threading
import time
import traceback
import numpy as np
import bpy
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from mathutils import Quaternion
from . import cuerpo as C, puente, reparto, choque, agarre
from .agarre import _s, _liso, _entre
from .arrastre import quieto

BASE, HECHA = "pull_to_pose_base", "pull_to_pose_hecha"     # nombres de las acciones guardadas, anotados en la accion viva
CIERRE = 3                                                  # a cuantos cuadros de un tramo se vuelve a la animacion base
LLEGA, SUELTA, TARDA = 10, 9, 5                             # cuadros para llegar, para soltar, y lo que tarda el otro en reaccionar
AFINA = 2                                                   # cuantos agarres se prueban tambien un poco corridos
ZONAS = {"CUELLO": ("neck_01", "head")}                     # zona: (hueso del que cuelga la mano, hueso donde termina)
CADENA = ("clavicle", "upperarm", "lowerarm", "hand")


# ---------------------------------------------------------------- calcular sin congelar la ventana
class Cancelado(Exception):
    pass


class Obrero:
    """Hace un calculo largo de a ratitos. Corre en otro hilo, pero nunca a la vez que Blender: mientras uno trabaja, el otro espera.
    Asi el calculo puede leer la escena sin peligro y la ventana se sigue dibujando."""

    def __init__(self, tarea):
        self.vez, self.toca = threading.Event(), threading.Event()
        self.tope, self.cuenta, self.cancelar = 0.0, 0, False
        self.listo, self.error, self.valor = False, "", None
        self.hilo = threading.Thread(target=self._correr, args=(tarea,), daemon=True)

    def _correr(self, tarea):
        self.vez.wait()
        try:
            if not self.cancelar:
                self.valor = tarea()
        except Cancelado:
            pass
        except Exception:
            self.error = traceback.format_exc()
        self.listo = True
        self.toca.set()

    def respirar(self):
        """Lo llama el calculo a cada rato: si ya uso su tiempo, le devuelve el turno a la ventana."""
        if threading.current_thread() is not self.hilo:
            return
        self.cuenta += 1
        if not self.cancelar and time.perf_counter() > self.tope:
            self.vez.clear()
            self.toca.set()
            self.vez.wait()
        if self.cancelar:
            raise Cancelado

    def seguir(self, segundos):
        """Lo llama la ventana: deja trabajar un rato al calculo. True cuando termino."""
        global RESPIRO
        if self.listo:
            return True
        if not self.hilo.is_alive():
            self.hilo.start()
        RESPIRO = self.respirar
        try:
            self.tope = time.perf_counter() + segundos
            self.toca.clear()
            self.vez.set()
            self.toca.wait()
        finally:
            RESPIRO = None
        return self.listo

    def parar(self):
        self.cancelar = True
        if self.hilo.is_alive():
            self.seguir(0)
        self.listo = True


RESPIRO = None


def respirar():
    if RESPIRO:
        RESPIRO()


# ---------------------------------------------------------------- acciones guardadas
def _bolsa(accion, ident):
    s = accion.slots.get(ident) if accion else None
    return action_get_channelbag_for_slot(accion, s) if s else None


def _viva(arm):
    ad = arm.animation_data
    return (ad.action, ad.action_slot.identifier) if ad and ad.action and ad.action_slot else (None, None)


def _curvas(bolsa):
    return {(f.data_path, f.array_index): f for f in bolsa.fcurves} if bolsa else {}


def _guardadas(arm):
    """(base, hecha) de este personaje, o (None, None)."""
    ac, _i = _viva(arm)
    r = [bpy.data.actions.get(ac.get(k, "")) if ac else None for k in (BASE, HECHA)]
    return tuple(r) if all(r) else (None, None)


def _guardar(arm):
    """Primera vez: guarda la animacion tal como esta."""
    base, hecha = _guardadas(arm)
    if base:
        return base, hecha
    ac, _i = _viva(arm)
    r = []
    for k, t in ((BASE, "sin pelea"), (HECHA, "con pelea")):
        x = ac.copy()
        x.name, x.use_fake_user = "%s (%s)" % (ac.name, t), True
        r.append((k, x))
    for k, x in r:
        ac[k] = x.name
    return r[0][1], r[1][1]


def _soltar_guardadas(arm):
    ac, _i = _viva(arm)
    for x in _guardadas(arm):
        if x:
            bpy.data.actions.remove(x)
    for k in (BASE, HECHA):
        if ac and k in ac:
            del ac[k]


def primera_clave(arm, t):
    """Si el personaje no tiene ninguna clave, guarda en el cuadro t la pose que se ve. True si hizo falta."""
    if _viva(arm)[0] is not None:
        return False
    for h in agarre.piel_de(arm).nombres:
        p = arm.pose.bones[h]
        p.keyframe_insert({"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(p.rotation_mode, "rotation_euler"), frame=t, group=h)
        p.keyframe_insert("location", frame=t, group=h)
    return True


def sin_claves(arm):
    """Deshace primera_clave: el personaje queda en la misma pose y sin animacion."""
    ac, _i = _viva(arm)
    arm.animation_data_clear()
    if ac and ac.users == 0:
        bpy.data.actions.remove(ac)


CLAVE = (("co", 2), ("handle_left", 2), ("handle_right", 2))
CLAVE_TIPO = ("interpolation", "handle_left_type", "handle_right_type", "easing")


def _leer_claves(f):
    n, r = len(f.keyframe_points), {}
    for k, m in CLAVE:
        r[k] = np.empty(n * m, np.float32)
        f.keyframe_points.foreach_get(k, r[k])
    for k in CLAVE_TIPO:
        r[k] = np.empty(n, np.int32)
        f.keyframe_points.foreach_get(k, r[k])
    return n, r


def _poner_claves(f, n, r):
    d = n - len(f.keyframe_points)
    if d:
        f.keyframe_points.clear()
        f.keyframe_points.add(n)
    for k in CLAVE_TIPO:
        f.keyframe_points.foreach_set(k, r[k])
    for k, _m in CLAVE:
        f.keyframe_points.foreach_set(k, r[k])
    f.update()


def _igual(a, b):
    return a[0] == b[0] and all(np.array_equal(a[1][k], b[1][k]) for k in a[1])


def _copiar(de, a, solo=None):
    """Deja las curvas de la bolsa a iguales a las de la bolsa de."""
    x, y = _curvas(de), _curvas(a)
    for k, f in y.items():
        if k not in x and (solo is None or solo(k)):
            a.fcurves.remove(f)
    for k, f in x.items():
        if solo is not None and not solo(k):
            continue
        g = y.get(k)
        if g is None:
            g = a.fcurves.new(k[0], index=k[1], group_name=f.group.name if f.group else "")
            g.extrapolation = f.extrapolation
        q = _leer_claves(f)
        if not _igual(q, _leer_claves(g)):
            _poner_claves(g, *q)


# ---------------------------------------------------------------- un personaje en el tiempo
class Actor:
    """La animacion de un personaje leida de una bolsa de curvas, mas lo que los bloques le van cambiando. No toca la escena."""

    def __init__(self, arm, bolsa):
        self.arm, self.e, self.R = arm, puente.esqueleto(arm), agarre.piel_de(arm)
        cv = _curvas(bolsa)
        self.cv = {}
        for h in self.R.nombres:
            for c in reparto.CANALES:
                k = 'pose.bones["%s"].%s' % (h, c)
                for i in range(4):
                    if (k, i) in cv:
                        self.cv.setdefault(h, {}).setdefault(c, {})[i] = cv[k, i]
        self.manos = {l: agarre.Mano(arm, l) for l in C.LADOS}
        self.ficha, self.nuevo, self.dedos, self._campos = {}, {}, {}, {}
        self.cm = [self.R.id[n] for n in self.e.nombres]
        M = np.array(arm.matrix_world)
        self.M, self.Mi = M, np.linalg.inv(M)
        self.de_puntas = False                          # si pararse en puntas de pie tambien cuenta como apoyarse

    def leer(self, t):
        """(cadera, giros, raiz, canales de todos los huesos) de la animacion guardada."""
        if t not in self.ficha:
            v = reparto.valores(self.arm, self.cv, self.R.nombres, t)
            B, L = choque._base(self.arm, self.R, v)
            D = puente.raiz(self.arm, v)
            t0, B0 = puente.armar(self.e, L[self.R.cadera], B[self.cm], D)
            self.ficha[t] = (t0, B0, D, (B, L))
        return self.ficha[t]

    def pose(self, t):
        """Cadera y giros con lo que ya cambiaron los bloques."""
        return self.nuevo[t] if t in self.nuevo else self.leer(t)[:2]

    def poner(self, t, cadera, giros):
        self.nuevo[t] = (cadera, giros)
        self._campos.pop(t, None)

    def fk(self, t):
        return self.e.fk(*self.pose(t))

    def giros_dedos(self, t, lado):
        B = self.leer(t)[3][0]
        r = {n: B[self.R.id[n]] for n in self.manos[lado].leer(self.arm)}
        r.update({n: g for n, g in self.dedos.get(t, {}).items() if n in r})
        return r

    def canales(self, t):
        """Canales de todos los huesos, con los cambios."""
        _t, _B, D, (B, L) = self.leer(t)
        if t not in self.nuevo and t not in self.dedos:
            return B, L
        B, L = B.copy(), L.copy()
        if t in self.nuevo:
            loc, propios = puente.desarmar(self.e, *self.nuevo[t], D)
            B[self.cm], L[self.R.cadera] = propios, loc
        for n, g in self.dedos.get(t, {}).items():
            B[self.R.id[n]] = g
        return B, L

    def campo(self, t, otro):
        """La piel de otro en el cuadro t, vista desde este personaje."""
        respirar()
        k = (t, self.arm.name)
        d = otro._campos.setdefault(t, {})
        if k not in d:
            d[k] = agarre.Campo(self.arm, otro.arm, otro.canales(t), .011)
        return d[k]

    def huesos_de(self, t, otro):
        """Matrices de los huesos de otro vistas desde este personaje (sin la piel, que es lo lento)."""
        R = otro.R
        return self.Mi @ otro.M @ R.pose(otro.canales(t), np.zeros((R.n + 1, 3)))

    def apoyados(self, ts):
        """Cuanto se apoya cada pie en el piso (z = 0 del mundo) en cada cuadro: {t: {hueso: 0 a 1}}. Entra y sale de a poco."""
        r = {t: {} for t in ts}
        esc = float(np.cbrt(abs(np.linalg.det(self.M[:3, :3])))) * self.e.talla
        mas = [ts[0] - 2, ts[0] - 1, *ts, ts[-1] + 1, ts[-1] + 2]
        for b in ("foot_l", "foot_r"):
            j = self.e.id[b]
            alto = self.R0_pie(j) * esc / self.e.talla
            H = np.array([self.M[:3, :3] @ self.e.fk(*self.leer(t)[:2])[1][j] + self.M[:3, 3] for t in mas])
            v = np.linalg.norm(np.gradient(H, axis=0), axis=1) / esc
            f = np.array([(1 - _s((h[2] - alto) / esc / .12 - .4)) * (1 - _s((x - .03) / .06)) for h, x in zip(H, v)])
            punta = self.arm.data.bones.get("ball" + b[4:])
            if self.de_puntas and punta:
                q = np.linalg.inv(self.e.R0[j]) @ (np.array(punta.head_local) - self.e.H0[j])
                P = np.array([(self.M[:3, :3] @ (H_[j] + R_[j] @ q) + self.M[:3, 3])[2] for R_, H_ in (self.e.fk(*self.leer(t)[:2]) for t in mas)])
                g = np.array([(1 - _s(((z - punta.head_local.z) / esc - .1) / .1)) * (1 - _s((x - .03) / .06)) for z, x in zip(P, v)])
                f = np.maximum(f, g)
            f = _liso(f, mas, 1.6)[2:-2]
            for t, x in zip(ts, f):
                if x > .04:
                    r[t][b] = min(1.0, x * 1.05)
        return r

    def R0_pie(self, j):
        """Alto del tobillo parado."""
        return float(self.e.H0[j, 2] - min(self.e.H0[:, 2].min(), self.e.T0[:, 2].min()))


# ---------------------------------------------------------------- buscar como agarrar
def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _gira(eje, a):
    return C.exp_rot((np.asarray(eje, float) * a)[None])[0]


def _pulgar(m):
    """Hacia que lado de la mano sale el pulgar (perpendicular a los dedos y a la palma)."""
    d = next((d for d in m.dedos if d[0].startswith("thumb")), None)
    y = np.array([0.0, 1.0, 0.0])
    if d is None:
        return _unit(np.cross(y, m.cara))
    v = (m.base[d[0]] @ m.hay[d[0]])[:3, 3]
    q = _unit(np.cross(y, m.cara))
    return q if v @ q > 0 else -q


def _arrimar(m, campo, R, p, hacia, tope=.4):
    """Avanza la mano en una direccion hasta que la palma toca la piel."""
    ido = 0.0
    for _ in range(14):
        s, _n = campo.mide(m.palma @ R.T + p)
        g = float(s.min()) - agarre.AIRE
        if abs(g) < .0007 or ido > tope:
            break
        p = p + hacia * g * .85
        ido += abs(g)
    return p


def _nota(m, campo, R, p, G, propia=None):
    """Que tan bien queda cerrada la mano: cerca de la piel en todos los tramos, y sin meterse. Mas chico es mejor.
    propia: la piel de la parte que se quiere agarrar; tocar otra cosa (el hombro, la mandibula) no cuenta como agarrar."""
    propia = campo if propia is None or len(propia.V) < 8 else propia
    raiz, lejos, hondo = m._raices(R, p, G), [], 0.0
    for d in m.dedos:
        Rp, pp = raiz[d[0]]
        for n in d:
            L = m.hay[n]
            pp, Rp = pp + Rp @ L[:3, 3], Rp @ L[:3, :3] @ G[n]
            P = m.puntos[n] @ Rp.T + pp
            hondo = max(hondo, -float(campo.mide(P)[0].min()))
            s = float(propia.mide(P)[0].min())
            lejos.append(min(max(s, 0), .08) * (1.6 if d[0].startswith("thumb") else 1.0))
    return float(np.mean(lejos)) * 40 + max(0.0, hondo - .004) * 60


def _asomar(m, campo, R, p, G, permiso=.003):
    """Abre un poco cada dedo que haya quedado metido, hasta que la piel lo deje."""
    G, abierta, raiz = dict(G), m.abierta(), m._raices(R, p, G)
    for d in m.dedos:
        respirar()

        def hondo(w):
            g = _entre({n: G[n] for n in d}, abierta, w)
            Rp, pp = raiz[d[0]]
            x = 0.0
            for n in d:
                L = m.hay[n]
                pp, Rp = pp + Rp @ L[:3, 3], Rp @ L[:3, :3] @ g[n]
                x = max(x, -float(campo.mide(m.puntos[n] @ Rp.T + pp)[0].min()))
            return x, g
        ws = np.linspace(0, 1, 9)
        xs = [hondo(w) for w in ws]
        i = next((i for i, x in enumerate(xs) if x[0] <= permiso), int(np.argmin([x[0] for x in xs])))
        if i and xs[i][0] <= permiso:
            lo, hi = ws[i - 1], ws[i]
            for _ in range(4):
                w = (lo + hi) / 2
                lo, hi = (lo, w) if hondo(w)[0] <= permiso else (w, hi)
            G.update(hondo(hi)[1])
        else:
            G.update(xs[i][1])
    return G


def buscar(m, campo, a, b, hombro, alturas=(.4, .6), suyo=None, arriba=None, prueba=None, corre=(0.0, 0.0)):
    """La mejor forma de rodear con la mano un cuello, un brazo o una pierna que va de a hasta b.
    prueba(R, p): cuanto le cuesta al cuerpo llegar ahi. corre: (giro, altura) que se le suma a mano.
    Devuelve (giro de la mano, lugar, dedos)."""
    largo = float(np.linalg.norm(b - a))
    u = (b - a) / largo
    arriba = u if arriba is None else arriba
    c0 = (a + b) / 2
    s = hombro - c0
    s = _unit(s - (s @ u) * u)
    campo = campo.cerca(c0, largo / 2 + m.radio + .2)
    propia = campo.solo(suyo) if suyo is not None else None
    if suyo is not None:                                # donde esta la piel de la parte que se agarra, segun de que lado se mire
        q = np.isin(campo.parte, list(suyo))
        V = campo.V[q] - a
        alto = V @ u
        eje_piel = V - np.outer(alto, u)
        q = (alto > -.1 * largo) & (alto < 1.1 * largo)
        eje_piel, alto = eje_piel[q], alto[q]
        radio = np.linalg.norm(eje_piel, axis=1)
    else:
        radio = np.zeros(0)

    def grosor(fuera, h):
        if len(radio) < 6:
            return .25 + largo * .3
        w = np.exp(-(1 - (eje_piel @ fuera) / (radio + 1e-9)) / .06 - ((alto - h * largo) / (.35 * largo)) ** 2) + 1e-9
        return float(w @ radio / w.sum())
    pul, cy = _pulgar(m), np.array([0.0, 1.0, 0.0])
    base = np.stack([cy, m.cara - (m.cara @ cy) * cy, pul], 1)
    base[:, 1] /= np.linalg.norm(base[:, 1])
    centro = m.palma.mean(0)
    centro = np.array([0.0, max(centro[1], .75 * m.largo[m.hueso]), 0.0])
    ligera = agarre.Mano.__new__(agarre.Mano)
    ligera.__dict__.update(m.__dict__)
    ligera.puntos, ligera.palma = dict(m.puntos), m.palma
    ligera.aligerar()

    def lugar(ang, alza, sg, h, mm):
        respirar()
        fuera = _gira(u, ang) @ s                       # de que lado del cuello queda la palma
        n = -fuera
        y = _unit(np.cross(u, n)) * sg
        y = _gira(n, alza) @ y
        x = np.stack([y, n, np.cross(y, n)], 1)
        w = base.copy()
        w[:, 2] = np.cross(w[:, 0], w[:, 1])
        R = x @ w.T
        g = grosor(fuera, h)
        q = a + u * largo * h + fuera * (g + .03) - R @ centro
        p = _arrimar(mm, campo, R, q, n)
        return R, p, max(0.0, float((p - q) @ fuera))     # lo ultimo: cuanto la aparta lo que haya al lado

    def facil(ang, alza, sg, h):
        R, p, tapa = lugar(ang, alza, sg, h, ligera)
        brazo = _unit(p - hombro)
        doblez = math.acos(max(-1, min(1, float(R[:, 1] @ brazo))))
        costo = 1.1 * max(0.0, doblez - .6) ** 2 + .35 * (1 - float((R @ pul) @ arriba)) + .15 * abs(ang) + 1.2 * float(np.linalg.norm(p - hombro)) + 12 * tapa
        return costo, ang, alza, sg, h, R, p

    def cierra(x):
        respirar()
        R, p = x[5], x[6]
        costo = x[0] + _nota(ligera, campo, R, p, ligera.agarrar(campo, R, p), propia)
        if propia is not None and len(propia.V) >= 8:       # la palma tambien: si algo la aparta, los dedos no llegan a rodear
            costo += 18 * min(max(float(propia.mide(ligera.palma @ R.T + p)[0].min()), 0.0), .1)
        return (costo,) + x[1:]

    ops = sorted((facil(ang, alza, sg, h) for ang in np.radians((-120, -90, -60, -30, 0, 30, 60, 90, 120)) for alza in np.radians((-35, 0, 35))
                  for sg in (1, -1) for h in alturas), key=lambda x: x[0])
    mejores = sorted((cierra(x) for x in ops[:26]), key=lambda x: x[0])
    for i, x in enumerate(mejores[:AFINA]):                 # los mejores se prueban tambien un poco corridos
        for k in (1.0, .5):
            y = x
            for da, dz, dh in ((.26, 0, 0), (-.26, 0, 0), (0, .3, 0), (0, -.3, 0), (0, 0, .15), (0, 0, -.15)):
                q = cierra(facil(x[1] + da * k, x[2] + dz * k, x[3], min(max(x[4] + dh * k, .15), .85)))
                y = q if q[0] < y[0] else y
            x = y
        mejores[i] = x
    if prueba:
        mejores = sorted(((x[0] + prueba(x[5], x[6]),) + x[1:] for x in mejores[:9]), key=lambda x: x[0])
    else:
        mejores.sort(key=lambda x: x[0])
    _c, ang, alza, sg, h, R, p = mejores[0]
    R, p, _t = lugar(ang + corre[0], alza, sg, h + corre[1], m)
    return R, p, _asomar(m, campo, R, p, m.agarrar(campo, R, p))


# ---------------------------------------------------------------- lo que le cuesta al cuerpo
BULTO = (("head", .5, .10), ("spine_05", .4, .13), ("lowerarm", .25, .045), ("lowerarm", .6, .04), ("upperarm", .6, .055))


def _pasa_por(actor, sol, lado, campo):
    """Cuanto se meten el brazo, la cabeza y el pecho en el otro (metros, sumados)."""
    e, x = actor.e, 0.0
    P, r = [], []
    for b, u, radio in BULTO:
        j = e.id[b + "_" + lado if b in CADENA else b]
        P.append(sol.H[j] + sol.R[j][:, 1] * u * e.largo[j])
        r.append(radio * e.talla)
    s, _n = campo.mide(np.array(P))
    return float(np.maximum(np.array(r) - s, 0).sum())


def _solo_brazo(sol, lado):
    """El calculo mueve nada mas que ese brazo: el resto del cuerpo queda como esta."""
    e = sol.e
    q = np.zeros(e.nd, bool)
    q[3:] = np.isin(e.gj, [e.id[b + "_" + lado] for b in CADENA])
    sol.act = np.flatnonzero(q)
    sol.mirada = 0.0


def _brazo(actor, t, lado, R, p, previa=None):
    """El brazo va hasta (R, p) sin mover el cuerpo."""
    e, j = actor.e, actor.e.id["hand_" + lado]
    t0, B0 = actor.pose(t)
    sol = C.Solucion(e, t0, B0)
    _solo_brazo(sol, lado)
    if previa is not None:
        g, ang = previa
        sol.B, sol.ang = B0 @ C.exp_rot(g), {k: list(a) for k, a in ang.items()}
        for k in e.bis:
            a0, a1 = sol.ang[k]
            sol.B[k] = C.exp_rot((e.eje[k] * a0)[None])[0] @ B0[k] @ C.exp_rot(np.array([[0.0, a1, 0.0]]))[0]
        sol.R, sol.H = e.fk(sol.t, sol.B)
    o = C.Objetivo().punto(j, (0, 0, 0), p, C.PESO_FIJO).giro(j, R, 30.0)
    for _ in range(4):
        respirar()
        if sol.resolver(o, 12, tol=5e-4):
            break
    return sol


def _pisar(e, sol, pies, R0, H0, o, suelto=None):
    """Agrega los pies al pedido. El que se apoya a medias queda entre su lugar y adonde lo llevaria el cuerpo."""
    for b, f in pies.items():
        j = e.id[b]
        if f > .97 or suelto is None:
            quieto(o, b, j, R0, H0)
        else:
            R, p = _mezcla(suelto.R[j], suelto.H[j], R0[j], H0[j], f)
            o.punto(j, (0, 0, 0), p, C.PESO_FIJO).giro(j, R, C.PESO_FIJO_GIRO * max(f, .1))


def _cuerpo(e, t0, B0, metas, pies, previa=None, guia=None, rapido=False):
    """Pose mas cercana a la que habia que pone las manos en su lugar, con los pies donde pisan."""
    def una(suelto):
        sol = C.Solucion(e, t0, B0)
        R0, H0 = sol.R0, sol.H0
        k = 1 + 1.5 * (1 - max(pies.values(), default=0.0))         # en el aire: primero estira el brazo, y si no alcanza va el cuerpo
        sol.pesos_rig[0] *= k
        sol.peso_cadera *= k
        if guia is not None:
            g, corrido = guia
            sol.anc_B, sol.anc_t = B0 @ C.exp_rot(g), t0 + corrido
            for j in e.bis:
                lo, hi = sol.blim[j]
                sol.anc_ang[j] = min(max(float(g[j] @ e.eje[j]), lo - sol.ang0[j]), hi - sol.ang0[j])
        ini = previa if suelto is None else (C.log_rot(np.swapaxes(B0, 1, 2) @ suelto.B), suelto.t - t0, suelto.ang)
        if ini is not None:
            g, corrido, ang = ini
            sol.B, sol.t, sol.ang = B0 @ C.exp_rot(g), t0 + corrido, {j: list(a) for j, a in ang.items()}
            for j in e.bis:
                a0, a1 = sol.ang[j]
                sol.B[j] = C.exp_rot((e.eje[j] * a0)[None])[0] @ B0[j] @ C.exp_rot(np.array([[0.0, a1, 0.0]]))[0]
            sol.R, sol.H = e.fk(sol.t, sol.B)
        o = C.Objetivo()
        _pisar(e, sol, pies if suelto is not None else {b: f for b, f in pies.items() if f > .97}, R0, H0, o, suelto)
        for j, (R, p) in metas.items():
            o.punto(j, (0, 0, 0), p, C.PESO_FIJO).giro(j, R, 45.0)
        for _ in range(1 if rapido else 5):
            respirar()
            if sol.resolver(o, 9 if rapido else 12, tol=5e-3 if rapido else 5e-4):
                break
        return sol
    sol = una(None)
    return una(sol) if not rapido and any(f <= .97 for f in pies.values()) else sol


def _marco(M):
    """Matriz de un hueso sin su escala: (giro, lugar)."""
    return M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0), M[:3, 3]


def _pega(M, rel):
    X = M @ rel
    return _marco(X)


def _rel(M, R, p):
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, p
    return np.linalg.inv(M) @ X


class Parche:
    """El pedazo de piel que queda bajo la mano. La mano va con esa piel y no con un hueso: donde el cuerpo se dobla, la piel
    se corre respecto a los huesos y la mano quedaria flotando o metida."""

    def __init__(self, m, campo, R, p, G, suyo):
        P, raiz = [m.palma @ R.T + p], m._raices(R, p, G)
        for d in m.dedos:
            Rp, pp = raiz[d[0]]
            for n in d:
                L = m.hay[n]
                pp, Rp = pp + Rp @ L[:3, 3], Rp @ L[:3, :3] @ G[n]
                P.append(m.puntos[n] @ Rp.T + pp)
        P = np.concatenate(P)
        q = np.flatnonzero(np.isin(campo.parte, list(suyo)) | (((campo.V - p) ** 2).sum(1) < m.radio ** 2))
        d = np.sqrt(((campo.V[q][:, None] - P[None]) ** 2).sum(2).min(1))
        w = np.exp(-(d / .03) ** 2)
        k = np.argsort(-w)[:160]
        self.q, self.w = q[k], w[k] / w[k].sum()
        self.X0 = campo.V[self.q]
        self.c0 = self.w @ self.X0

    def lugar(self, campo):
        """Cuanto se movio ese pedazo: matriz que lleva lo de aquel cuadro a este."""
        X = campo.V[self.q]
        c = self.w @ X
        U, _S, Vt = np.linalg.svd((X - c).T @ ((self.X0 - self.c0) * self.w[:, None]))
        D = np.diag((1, 1, np.sign(np.linalg.det(U @ Vt))))
        M = np.eye(4)
        M[:3, :3] = U @ D @ Vt
        M[:3, 3] = c - M[:3, :3] @ self.c0
        return M


def _asentar(yo, el, m, metas, ts):
    """La palma queda justo sobre la piel en todo el tramo: ni flotando ni metida. metas: {t: (giro, lugar)}. Devuelve cuanto correrla."""
    d = []
    for t in ts:
        R, p = metas[t]
        s, _n = yo.campo(t, el).cerca(p, m.radio_palma + .08).mide(m.palma @ R.T + p)
        d.append(max(-.035, min(.05, agarre.AIRE - float(s.min()))))
    d = _liso(np.array(d), ts, 2.5)
    return {t: -(metas[t][0] @ m.cara) * x for t, x in zip(ts, d)}


def _mezcla(R0, p0, R1, p1, w, arco=None):
    """De (R0, p0) a (R1, p1)."""
    R = C.exp_rot(C.log_rot((R1 @ R0.T)[None]) * w)[0] @ R0
    p = p0 + (p1 - p0) * w
    return R, p if arco is None else p + arco


# ---------------------------------------------------------------- el que recibe
def _vaiven(t, fps, k):
    """Movimiento de alguien que forcejea: varias ondas que no se repiten. k: otra parte del cuerpo, otro movimiento."""
    x = 2 * math.pi * t / fps
    return .62 * math.sin(1.35 * x + 1.7 * k) + .36 * math.sin(2.3 * x + 2.9 * k + .6) + .18 * math.sin(3.7 * x + 4.1 * k)


def reaccionar(yo, el, zona, c0, c1, ts, voluntad, empuje, fps):
    """Lo que hace el cuerpo del agarrado: el golpe del agarre, el forcejeo y, si no tiene fuerzas, como cuelga.
    empuje: direccion (en su espacio) en que llega la mano. voluntad: 0 flojo, 1 se resiste con todo."""
    e = yo.e
    fuerza, flojo = max(0.0, (voluntad - .12) / .88), max(0.0, (.4 - voluntad) / .4)
    cola = SUELTA * (1 + flojo)                         # sin fuerza tarda mas en volver a mover los brazos
    pies = yo.apoyados(ts)
    abajo = yo.Mi[:3, :3] @ np.array((0.0, 0.0, -1.0))
    abajo = _unit(abajo)
    cuello = [e.id[x] for x in ("neck_01", "neck_02")]
    cab, col = e.id["head"], [e.id["spine_%02d" % i] for i in range(1, 6)]
    cae = {}
    if flojo > 0:                                       # sin fuerza, todo cae hacia el piso
        partes = [(cab, .5), (cuello[0], .15)] + [(e.id["upperarm_" + s], .75) for s in C.LADOS] + [(e.id["thigh_" + s], .5) for s in C.LADOS]
        ys = np.array([yo.fk(t)[0][:, :, 1] for t in ts])
        for j, cuanto in partes:
            v = np.array([agarre._giro_a(y, abajo) for y in ys[:, j]])
            x = np.linalg.norm(v, axis=1, keepdims=True)
            v = v * np.array([[1 - _s((a - 1.9) / 1.0)] for a in x[:, 0]])     # patas arriba no hay un lado claro para caer
            cae[j] = _liso(v, ts, 3.0) * cuanto * flojo
    for i_t, t in enumerate(ts):
        d = t - c0
        if d < 0:
            continue
        w = _s((d + 1) / 5) * (1 - _s((t - c1) / cola))
        if w < 1e-3:
            continue
        t0, B0 = yo.pose(t)
        R, H = e.fk(t0, B0)
        G = np.zeros((e.n, 3))                          # giros en el espacio del esqueleto
        u = _unit(H[cab] - H[cuello[0]])
        eje = np.cross(u, empuje)                       # la mano llega y el cuello se va con ella; la cabeza se atrasa
        golpe = math.exp(-d / 5.0) * math.sin(math.pi * min(d + 1, 9) / 7.0)
        for j in cuello:
            G[j] += eje * .16 * golpe
        G[cab] -= eje * .24 * math.exp(-d / 5.0) * math.sin(math.pi * min(d + 1, 10) / 6.0)
        for j in col[2:]:
            G[j] += eje * .05 * golpe
        if fuerza > 0:
            rafaga = (.62 + .38 * math.sin(2 * math.pi * .55 * d / fps + .4)) * (.55 + .45 * math.exp(-d / (3.0 * fps)))
            a = fuerza * rafaga
            ejes = R[cab].T
            G[cab] += a * R[cab] @ np.array((.10 * _vaiven(d, fps, 0), .22 * _vaiven(d, fps, 1), .16 * _vaiven(d, fps, 2)))
            for k, j in enumerate(cuello):
                G[j] += a * R[j] @ np.array((.05 * _vaiven(d - 1, fps, 0), .09 * _vaiven(d - 1, fps, 1), .07 * _vaiven(d - 1, fps, 2)))
            for k, j in enumerate(col):                 # la espalda empuja un poco despues que la cabeza
                q = d - 2 - .5 * (4 - k)
                G[j] += a * R[j] @ np.array((.045 * _vaiven(q, fps, 3), .05 * _vaiven(q, fps, 4), .04 * _vaiven(q, fps, 5)))
        doblar = {}
        for i, s in enumerate(C.LADOS):
            libre = 1 - pies[t].get("foot_" + s, 0.0)
            if fuerza > 0 and libre > 0:                    # patalea, una pierna y despues la otra
                q = _vaiven(d - 2 + i * .37 * fps, fps, 6)
                j = e.id["thigh_" + s]
                G[j] += fuerza * libre * R[j] @ np.array((.26 * q, .05 * _vaiven(d, fps, 7 + i), .07 * _vaiven(d, fps, 9 + i)))
                doblar[e.id["calf_" + s]] = fuerza * libre * .34 * max(-.4, _vaiven(d - 5 + i * .37 * fps, fps, 6))
            if fuerza > 0:                              # hombros y brazos acompanan; si agarran, despues se corrige
                j = e.id["upperarm_" + s]
                G[j] += fuerza * R[j] @ np.array((.16 * _vaiven(d, fps, 11 + i), .06 * _vaiven(d, fps, 13 + i), .14 * _vaiven(d, fps, 15 + i)))
        if flojo > 0:
            for j, v in cae.items():
                pisa = pies[t].get("foot_" + e.nombres[j][-1], 0) if e.nombres[j].startswith("thigh") else 0
                G[j] += v[i_t] * (1 - pisa) * (.9 + .1 * math.sin(2 * math.pi * 1.1 * d / fps + j))
            for s in C.LADOS:
                doblar[e.id["calf_" + s]] = doblar.get(e.id["calf_" + s], 0) * (1 - flojo)
        B = B0.copy()
        g = np.einsum("nji,nj->ni", R, G) * w           # cada giro, en los ejes de su hueso
        for j in range(e.n):
            if j not in e.bis and np.abs(g[j]).max() > 0:
                B[j] = B0[j] @ C.exp_rot(g[j][None])[0]
        for j, a in doblar.items():
            lo, hi = e.bis_lim[j]
            q = C.mat_quat(B0[j][None])[0]
            ya = (2 * math.atan2(float(q[1:] @ e.eje[j]), float(q[0])) + math.pi) % (2 * math.pi) - math.pi
            a = min(max(a * w, lo - ya), hi - ya) if lo < ya < hi else 0.0
            B[j] = _gira(e.eje[j], a) @ B0[j]
        # nadie pasa los limites de su cuerpo, y los pies que estaban en el piso siguen ahi
        sol = C.Solucion(e, t0, B0)
        v, m = C.log_rot(B[e.lim_j]), e.lim_j
        B[m] = C.exp_rot(np.clip(v, sol.lo, sol.hi))
        if pies[t]:
            sol = C.Solucion(e, t0, B)
            o = C.Objetivo()
            _pisar(e, sol, pies[t], R, H, o, sol)
            sol.mirada = 0.0
            for _ in range(3):
                if sol.resolver(o, 10, tol=5e-4):
                    break
            yo.poner(t, sol.t, sol.B)
        else:
            yo.poner(t, t0, B)


def correr(yo, ts, cuanto):
    """Lleva el cuerpo entero (o el torso, si tiene los pies en el piso) hacia donde lo jalan. cuanto: {t: vector}."""
    e, pies = yo.e, yo.apoyados(ts)
    for t in ts:
        x = cuanto.get(t)
        if x is None or np.linalg.norm(x) < 1e-4:
            continue
        t0, B0 = yo.pose(t)
        if max(pies[t].values(), default=0) < .5:
            yo.poner(t, t0 + x, B0)
            continue
        sol = C.Solucion(e, t0, B0)
        o = C.Objetivo().punto(e.id["neck_01"], (0, 0, 0), sol.H0[e.id["neck_01"]] + x, 60.0)
        _pisar(e, sol, pies[t], sol.R0, sol.H0, o)
        for _ in range(4):
            if sol.resolver(o, 12, tol=5e-4):
                break
        yo.poner(t, sol.t, sol.B)


# ---------------------------------------------------------------- el que agarra
def _tomadas(yo, el, ts, menos):
    """Otras manos que ya tocaban al otro en la animacion: {t: {hueso: (parte del otro, lugar relativo, firmeza)}}."""
    r = {}
    for t in ts:
        F, (R, H) = yo.campo(t, el), yo.e.fk(*yo.leer(t)[:2])
        for l, m in yo.manos.items():
            if l == menos:
                continue
            j = yo.e.id[m.hueso]
            c = F.cerca(H[j], m.radio)
            h = agarre._donde_agarra(m, c, R[j], H[j])
            if h is not None:
                g = float(c.mide(m.palma @ R[j].T + H[j])[0].min())
                f = min(1.0, max(0.0, 1 - (g - .02) / .03))
                if f > 0:
                    r.setdefault(t, {})[j] = (h, _rel(F.huesos[h], R[j], H[j]), f)
    ts = list(ts)
    for l in yo.manos:                                  # entra y sale de a poco, asi la mano no salta
        j = yo.e.id["hand_" + l]
        f = _liso(np.array([r.get(t, {}).get(j, (0, 0, 0.0))[2] for t in ts], float), ts, 2.0)
        hay = [t for t in ts if j in r.get(t, {})]
        como = {t: r[t][j][:2] for t in hay}
        for t, x in zip(ts, f):
            if hay and x > .03:
                h, rel = como[min(hay, key=lambda y: abs(y - t))]
                if t not in como:                       # todavia no toca: va con esa parte, pero desde donde esta
                    R, H = yo.e.fk(*yo.leer(t)[:2])
                    rel = _rel(yo.campo(t, el).huesos[h], R[j], H[j])
                r.setdefault(t, {})[j] = (h, rel, min(float(x), 1.0))
            elif j in r.get(t, {}):
                del r[t][j]
    return r


def llevar(yo, el, lado, parche, X, c0, c1, n_in, otras, rapido=False):
    """El cuerpo del que agarra: llega al cuello en c0, va con el hasta c1. Devuelve {t: (solucion, lo que falto)}."""
    e, j = yo.e, yo.e.id["hand_" + lado]
    ts = list(range(c0 - n_in, c1 + 1))
    pies, metas = yo.apoyados(ts), {}
    justo = {t: _pega(parche.lugar(yo.campo(t, el)), X) for t in ts}
    corre = _asentar(yo, el, yo.manos[lado], justo, ts)
    for t in ts:
        M = yo.campo(t, el).huesos
        R1, p1 = justo[t][0], justo[t][1] + corre[t]
        mt = {}
        if t < c0:
            R0, H0 = yo.fk(t)
            u = (t - (c0 - n_in)) / n_in
            w = u * u * u * (10 - 15 * u + 6 * u * u)
            atras = R1 @ yo.manos[lado].cara            # llega con la palma por delante, no de costado a traves del cuerpo
            mt[j] = _mezcla(R0[j], H0[j], R1, p1, w, -atras * .09 * e.talla * math.sin(math.pi * w))
        else:
            mt[j] = (R1, p1)
        for k, (hh, rr, f) in otras.get(t, {}).items():
            R0, H0 = yo.fk(t)
            mt[k] = _mezcla(R0[k], H0[k], *_pega(M[hh], rr), f)
        metas[t] = mt
    sale = {}
    for paso in ((1,) if rapido else (1, -1)):
        previa, t = None, c0 if paso > 0 else c0 - 1
        if paso < 0:
            previa = sale[c0][0]
        while c0 - n_in <= t <= c1:
            sol = _cuerpo(e, *yo.pose(t), metas[t], pies[t], previa, rapido=True)
            previa = (C.log_rot(np.swapaxes(sol.B0, 1, 2) @ sol.B), sol.t - sol.t0, sol.ang)
            sale[t] = (previa, sol)
            t += paso
    if rapido:                                          # solo para saber cuanto se estira
        return {t: (sale[t][1], metas[t][j][1] - sale[t][1].H[j]) for t in sale}
    g, d = np.array([sale[t][0][0] for t in ts]), np.array([sale[t][0][1] for t in ts])
    gs, ds, final = _liso(g, ts, 1.3), _liso(d, ts, 1.3), {}
    for i, t in enumerate(ts):
        sol = _cuerpo(e, *yo.pose(t), metas[t], pies[t], sale[t][0], (gs[i], ds[i]))
        final[t] = (sol, metas[t][j][1] - sol.H[j])
    return final


def _volver(yo, t1, n, sol, pies_en=None):
    """Despues de soltar, el cuerpo vuelve de a poco a su animacion. sol: la pose del ultimo cuadro agarrado."""
    e = yo.e
    gb, db = C.log_rot(np.swapaxes(sol.B0, 1, 2) @ sol.B), sol.t - sol.t0
    ts = list(range(t1 + 1, t1 + n))
    pies = yo.apoyados(ts) if ts else {}
    for k, t in enumerate(ts, 1):
        w = 1 - _s(k / n)
        t0, B0 = yo.pose(t)
        R0, H0 = e.fk(t0, B0)
        s = C.Solucion(e, t0 + db * w, B0 @ C.exp_rot(gb * w))
        if pies[t]:
            o = C.Objetivo()
            _pisar(e, s, pies[t], R0, H0, o, s)
            s.mirada = 0.0
            s.resolver(o, 12, tol=5e-4)
        yo.poner(t, s.t, s.B)
    return ts


def _dedos(yo, el, lado, G, c0, c1, n_in, n_out, tal_cual=False):
    """La mano se abre en el camino, cierra al llegar y se abre al soltar. Mientras agarra, cada dedo cede si la piel lo empuja."""
    m, j = yo.manos[lado], yo.e.id["hand_" + lado]
    abierta, ts, Gs = m.abierta(), list(range(c0, c1 + 1)), []
    for t in ts:
        R, H = yo.fk(t)
        Gs.append(G if tal_cual else _asomar(m, yo.campo(t, el).cerca(H[j], m.radio + .04), R[j], H[j], G))
    W = np.exp(-(np.array(ts, float)[:, None] - np.array(ts, float)[None]) ** 2 / (2 * 1.2 ** 2))
    W /= W.sum(1, keepdims=True)
    liso = {n: agarre._prom_giros(np.array([g[n] for g in Gs]), W) for n in G}
    firme = lambda i: {n: x[i] for n, x in liso.items()}
    for t in range(c0 - n_in, c1 + n_out):
        G0 = yo.giros_dedos(t, lado)
        if t < c0:
            u = (t - (c0 - n_in)) / n_in
            x = _entre(G0, abierta, _s(u / .6))
            x = _entre(x, firme(0), _s((u - .7) / .3) * .8)
        elif t <= c1:
            x = firme(t - c0)
        else:
            u = (t - c1) / n_out
            x = _entre(_entre(firme(-1), abierta, _s(u / .35)), G0, _s((u - .35) / .65))
        yo.dedos.setdefault(t, {}).update(x)


def _acompanar(yo, el, otras, menos):
    """Las manos del agarrado que ya tocaban al otro siguen en su lugar, aunque ese cuerpo se haya movido."""
    for t, x in sorted(otras.items()):
        F = yo.huesos_de(t, el)
        for l in C.LADOS:
            j = yo.e.id["hand_" + l]
            if l in menos or j not in x:
                continue
            h, rel, f = x[j]
            R, H = yo.fk(t)
            R1, p1 = _mezcla(R[j], H[j], *_pega(F[h], rel), f)
            if np.linalg.norm(p1 - H[j]) > .002:
                sol = _brazo(yo, t, l, R1, p1)
                yo.poner(t, sol.t, sol.B)


def _despejar(yo, el, lados, ts):
    """Las manos que cuelgan o se mueven sueltas pasan por afuera del otro cuerpo."""
    for l in lados:
        m, j, d = yo.manos[l], yo.e.id["hand_" + l], []
        for t in ts:
            R, H = yo.fk(t)
            c = yo.campo(t, el).cerca(H[j], m.radio + .05)
            d.append(m.sacar(c, R[j], H[j], tope=.2, espalda=0.0) if len(c.V) >= 8 else np.zeros(3))
        d = _liso(np.array(d), ts, 1.8)
        for i, t in enumerate(ts):
            x = d[i] * min(1.0, (min(i, len(ts) - 1 - i)) / 4)      # en los bordes, como estaba
            if np.linalg.norm(x) > .003:
                R, H = yo.fk(t)
                sol = _brazo(yo, t, l, R[j], H[j] + x)
                yo.poner(t, sol.t, sol.B)


# ---------------------------------------------------------------- el bloque Agarra
def _prueba(yo, el, cuadros, lado, hueso, pies):
    """Cuanto le cuesta al cuerpo ese agarre, mirando tambien lo que viene despues: el otro se mueve mientras lo tiene."""
    e, j, h = yo.e, yo.e.id["hand_" + lado], el.R.id[hueso]
    F = {t: yo.campo(t, el) for t in cuadros}
    cs = {t: F[t].cerca(F[t].huesos[h][:3, 3], .8) for t in cuadros}
    Mi = np.linalg.inv(F[cuadros[0]].huesos[h])

    def prueba(R, p):
        X, r = np.eye(4), 0.0
        X[:3, :3], X[:3, 3] = R, p
        for t in cuadros:
            Rt, pt = _pega(F[t].huesos[h], Mi @ X)
            sol = _cuerpo(e, *yo.pose(t), {j: (Rt, pt)}, {b: 1.0 for b, f in pies[t].items() if f > .5}, rapido=True)
            falta = float(np.linalg.norm(sol.H[j] - pt))
            gira = float(np.linalg.norm(C.log_rot((sol.R[j] @ Rt.T)[None])[0]))
            r += 14 * _pasa_por(yo, sol, lado, cs[t]) + 6 * min(falta, .3) + 1.2 * gira + 1.0 * float(np.linalg.norm(sol.t - sol.t0))
        return r / len(cuadros)
    return prueba


def mano_cerca(yo, el, t, zona):
    """Que mano le queda mas a mano para esa zona."""
    M = yo.huesos_de(t, el)
    c = sum(M[el.R.id[x]][:3, 3] for x in ZONAS[zona]) / 2
    H = yo.fk(t)[1]
    return min(C.LADOS, key=lambda l: np.linalg.norm(H[yo.e.id["hand_" + l]] - c) + .5 * np.linalg.norm(H[yo.e.id["upperarm_" + l]] - c))


def _suyos(R, a, b):
    """Huesos desde a hasta b, sin contar b."""
    r, k = [], R.id[b]
    while k >= 0 and k != R.id[a]:
        k = R.padre[k]
        r.append(k)
    return r


def agarra(q, yo, el, fps):
    """Calcula un bloque. q: diccionario del bloque. Devuelve los datos del agarre y avisos."""
    c0, c1, aviso = q["desde"], max(q["hasta"], q["desde"] + 1), []
    hueso, fin = ZONAS[q["zona"]]
    lado = q["mano"] if q["mano"] in C.LADOS else mano_cerca(yo, el, c0, q["zona"])
    m, e, j = yo.manos[lado], yo.e, yo.e.id["hand_" + lado]
    n_in = min(LLEGA, max(3, q.get("llega", LLEGA)))
    ts = list(range(c0 - n_in, c1 + SUELTA + 1))
    otras = _tomadas(yo, el, range(c0 - n_in, c1 + 1), lado)
    suyas = _tomadas(el, yo, range(c0 - n_in, c1 + SUELTA), "")
    # 1. donde agarra, visto en el cuadro en que llega
    F = yo.campo(c0, el)
    a, b = (F.huesos[el.R.id[x]][:3, 3] for x in (hueso, fin))
    hombro = yo.fk(c0)[1][e.id["upperarm_" + lado]]
    pies = yo.apoyados(ts)
    mira = sorted({c0, min(c0 + 6, c1), min(c0 + 14, c1), (c0 + 2 * c1) // 3})
    d = q.get("datos") or {}
    if d.get("lado") == lado and d.get("a_mano") and "rel" in d:
        rel, G = np.array(d["rel"]), {n: np.array(g) for n, g in d["dedos"].items()}
    else:
        R, p, G = buscar(m, F, a, b, hombro, suyo=_suyos(el.R, hueso, fin), prueba=_prueba(yo, el, mira, lado, hueso, pies), corre=(q["giro"], q["altura"]))
        rel = _rel(F.huesos[el.R.id[hueso]], R, p)
    X0 = F.huesos[el.R.id[hueso]] @ rel
    parche = Parche(m, F, *_marco(X0), G, _suyos(el.R, hueso, fin))
    d_mano = d.get("a_mano") and d.get("lado") == lado
    # 2. el otro acusa el agarre y forcejea
    X = np.linalg.inv(el.M) @ yo.M
    empuje = X[:3, :3] @ ((a + b) / 2 - hombro)
    ley = list(range(c0, c1 + SUELTA + 1 + (SUELTA if q["voluntad"] < .4 else 0)))
    reaccionar(el, yo, q["zona"], c0, c1, ley, q["voluntad"], _unit(empuje), fps)
    # 3. el que agarra llega y se mantiene. Lo que el cuerpo tendria que estirarse de mas, lo pone el otro: lo jalan
    va = llevar(yo, el, lado, parche, X0, c0, c1, n_in, otras, True)
    tt = list(range(c0, c1 + 1))
    falta = np.array([va[t][1] for t in tt])
    ida = np.array([va[t][0].t - va[t][0].t0 for t in tt])
    pide = -(falta + ida * q.get("jala", .6))
    pide = np.array([x * min(1.0, .4 * e.talla / max(np.linalg.norm(x), 1e-9)) for x in _liso(pide, tt, 3.0)])
    if np.linalg.norm(falta[0]) > .04 * e.talla:
        aviso.append("lejos")
    if np.abs(pide).max() > .004:
        Y = np.linalg.inv(X)
        cor, corto = {}, np.linalg.norm(falta[0]) > .01
        for t in ley:
            i = min(t - c0, len(tt) - 1)
            w = _s((t - c0 + 1) / 8) * (1 - _s((t - c1) / SUELTA))
            cor[t] = X[:3, :3] @ pide[i] * w
        if corto:                                       # ni inclinandose llega: el otro se acerca un poco antes
            for k in range(1, 7):
                cor[c0 - k] = X[:3, :3] @ -falta[0] * _s(1 - k / 7)
            for t in ley[:9]:
                cor[t] = cor[t] + X[:3, :3] @ -falta[0] * (1 - _s((t - c0 + 1) / 8))
        correr(el, sorted(cor), cor)
    va = llevar(yo, el, lado, parche, X0, c0, c1, n_in, otras)
    for t, (sol, _f) in va.items():
        yo.poner(t, sol.t, sol.B)
    _volver(yo, c1, SUELTA, va[c1][0])
    _dedos(yo, el, lado, G, c0, c1, n_in, SUELTA, bool(d_mano))
    # 4. el otro se lleva las manos al brazo que lo agarra
    quiere = [] if q["voluntad"] < .3 else [("lowerarm_" + lado, "hand_" + lado, (.35, .55), 5)]
    if q["voluntad"] >= .6:
        quiere.append(("upperarm_" + lado, "lowerarm_" + lado, (.45, .65), 9))
    usadas, tomas = [], []
    for h0, h1, alturas, espera in quiere:
        llega = c0 + espera + 2
        if llega + 4 > c1:
            continue
        r = _defenderse(el, yo, h0, h1, alturas, llega, c1, usadas)
        if r is None:
            continue
        usadas.append(r)
        tomas.append((r, h0, llega))
    _acompanar(el, yo, suyas, usadas)
    _despejar(el, yo, [l for l in C.LADOS if l not in usadas], list(range(c0 - n_in, ley[-1] + 1)))
    datos = {"lado": lado, "rel": np.round(rel, 6).tolist(), "dedos": {n: np.round(g, 6).tolist() for n, g in G.items()}, "a_mano": bool(d_mano)}
    return datos, aviso, (c0 - n_in, ley[-1]), tomas


def _defenderse(yo, el, h0, h1, alturas, llega, c1, usadas):
    """Una mano del agarrado va al brazo del que lo agarra y se queda ahi hasta que lo suelta. Devuelve el lado, o None si no llega."""
    F = yo.campo(llega, el)
    a, b = (F.huesos[el.R.id[x]][:3, 3] for x in (h0, h1))
    e, H, mejor = yo.e, yo.fk(llega)[1], None
    n = 7
    for l in C.LADOS:
        if l in usadas:
            continue
        m, j, hombro = yo.manos[l], e.id["hand_" + l], H[e.id["upperarm_" + l]]
        campo = F.cerca((a + b) / 2, .7)

        def prueba(R, p):
            sol = _brazo(yo, llega, l, R, p)
            falta = float(np.linalg.norm(sol.H[j] - p))
            return 14 * falta + 1.2 * float(np.linalg.norm(C.log_rot((sol.R[j] @ R.T)[None])[0])) + 6 * _pasa_por(yo, sol, l, campo)
        R, p, G = buscar(m, F, a, b, hombro, alturas, suyo=[el.R.id[h0]], prueba=prueba)
        sol = _brazo(yo, llega, l, R, p)
        falta = float(np.linalg.norm(sol.H[j] - p))
        x = falta * 10 + float(np.linalg.norm(C.log_rot((sol.R[j] @ R.T)[None])[0])) + _nota(m, campo, sol.R[j], sol.H[j], G)
        if falta < .05 * e.talla and (mejor is None or x < mejor[0]):
            mejor = (x, l, _rel(F.huesos[el.R.id[h0]], R, p), G)
    if mejor is None:
        return None
    _x, l, rel, G = mejor
    j, m = e.id["hand_" + l], yo.manos[l]
    ts = list(range(llega - n, c1 + 1))
    X0 = F.huesos[el.R.id[h0]] @ rel
    parche, metas = Parche(m, F, *_marco(X0), G, [el.R.id[h0]]), {}
    justo = {t: _pega(parche.lugar(yo.campo(t, el)), X0) for t in ts}
    corre = _asentar(yo, el, m, justo, ts)
    for t in ts:
        R1, p1 = justo[t][0], justo[t][1] + corre[t]
        if t < llega:
            R0, H0 = yo.fk(t)
            u = (t - llega + n) / n
            w = u * u * u * (10 - 15 * u + 6 * u * u)
            metas[t] = _mezcla(R0[j], H0[j], R1, p1, w, -(R1 @ m.cara) * .10 * e.talla * math.sin(math.pi * w))
        else:
            metas[t] = (R1, p1)

    def seguir(orden, previa=None):
        r = {}
        for t in orden:
            sol = _brazo(yo, t, l, *metas[t], previa)
            previa = (C.log_rot(np.swapaxes(sol.B0, 1, 2) @ sol.B), sol.ang)
            r[t] = (previa, sol)
        return r

    def salto(r):                                       # el giro mas grande del brazo de un cuadro al siguiente
        js, tt = [e.id[b + l] for b in ("upperarm_", "lowerarm_", "hand_")], sorted(r)
        B = np.array([r[t][1].B[js] for t in tt])
        return max((float(np.linalg.norm(C.log_rot(np.swapaxes(x, 1, 2) @ y), axis=1).max()) for x, y in zip(B, B[1:])), default=0.0)
    quieta = [t for t in ts if t >= llega]
    sale = seguir(quieta)
    if salto(sale) > .7:                                # el codo salta a mitad del agarre: se prueba de atras para adelante
        otra = seguir(quieta[::-1])
        if salto(otra) < salto(sale):
            sale = otra
    sale.update(seguir([t for t in reversed(ts) if t < llega], sale[llega][0]))
    g = _liso(np.array([sale[t][0][0] for t in ts]), ts, 1.0)
    for i, t in enumerate(ts):
        if t < llega:                                   # en el camino importa que sea suave; agarrado, que sea justo
            yo.poner(t, sale[t][1].t0, sale[t][1].B0 @ C.exp_rot(g[i]))
        else:
            yo.poner(t, sale[t][1].t, sale[t][1].B)
    _volver(yo, c1, SUELTA, sale[c1][1])
    _dedos(yo, el, l, G, llega, c1, n, SUELTA)
    return l


# ---------------------------------------------------------------- los bloques de la escena
def bloques(escena):
    return sorted((b for b in escena.pull_to_pose_pelea if b.quien and b.a_quien and b.quien != b.a_quien), key=lambda b: (b.desde, b.hasta))


def _escritos(arm):
    ac, _i = _viva(arm)
    return set(json.loads(ac.get(HECHA + "_cuadros", "[]"))) if ac else set()


def _hueso_de(ruta):
    return ruta.split('"')[1] if ruta.startswith('pose.bones["') else ""


def _absorber(arm, mios):
    """Lo que se cambio a mano desde el ultimo calculo pasa a la animacion base, para no perderlo.
    mios: bloques donde este personaje es el que agarra. Si le retocaron esa mano, ese pasa a ser el agarre."""
    ac, ident = _viva(arm)
    base, hecha = _guardadas(arm)
    viva, hb, bb = _bolsa(ac, ident), _bolsa(hecha, ident), _bolsa(base, ident)
    cv, ch, cb = _curvas(viva), _curvas(hb), _curvas(bb)
    distintas = {k for k in set(cv) | set(ch) if k not in cv or k not in ch or not _igual(_leer_claves(cv[k]), _leer_claves(ch[k]))}
    if not distintas:
        return False
    escritos = sorted(_escritos(arm))
    A, V, H = Actor(arm, bb), Actor(arm, viva), Actor(arm, hb)
    cambio = {}                                         # {hueso: {cuadro: (giro nuevo, lugar nuevo)}}
    for h in {_hueso_de(k[0]) for k in distintas} & set(A.R.id):
        i = A.R.id[h]
        for t in escritos:
            (b0, l0), (bv, lv), (bh, lh) = (x.leer(t)[3] for x in (A, V, H))
            g, d = bh[i].T @ bv[i], lv[i] - lh[i]
            if np.abs(g - np.eye(3)).max() > 2e-4 or np.abs(d).max() > 2e-5:
                cambio.setdefault(h, {})[t] = (b0[i] @ g, l0[i] + d)
    for b in mios:                                      # la mano que agarra
        d = json.loads(b.datos) if b.datos else {}
        if "rel" not in d:
            continue
        _retoque_del_agarre(b, d, V, H)
    # fuera de lo que escribieron los bloques, la base es lo que se ve
    dentro = set(escritos)
    for k in distintas:
        if k not in cv:                                 # borraron la curva entera
            if k in cb and not any(k in cb and _hueso_de(k[0]) == h for h in cambio):
                bb.fcurves.remove(cb[k])
            continue
        n, x = _leer_claves(cv[k])
        q = np.array([round(float(t)) not in dentro for t in x["co"][::2]], bool) if n else np.zeros(0, bool)
        f = cb.get(k)
        if f is None:
            if not q.any():
                continue
            f = bb.fcurves.new(k[0], index=k[1], group_name=_hueso_de(k[0]))
        m, y = _leer_claves(f)
        s = np.array([round(float(t)) in dentro for t in y["co"][::2]], bool) if m else np.zeros(0, bool)
        z = {}
        for c in x:
            w = 2 if c in ("co", "handle_left", "handle_right") else 1
            z[c] = np.concatenate([x[c].reshape(-1, w)[q], y[c].reshape(-1, w)[s]])
        o = np.argsort(z["co"][:, 0], kind="stable")
        _poner_claves(f, len(o), {c: v[o].ravel() for c, v in z.items()})
    cb = _curvas(bb)
    for h, ts in cambio.items():
        p = arm.pose.bones[h]
        canal = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(p.rotation_mode, "rotation_euler")
        for t, (g, l) in ts.items():
            q = Quaternion(C.mat_quat(g[None])[0])
            antes = [cb[r, i].evaluate(t) if (r := 'pose.bones["%s"].%s' % (h, canal), i) in cb else None for i in range(4 if canal != "rotation_euler" else 3)]
            if canal == "rotation_quaternion":
                if None not in antes and sum(a * b for a, b in zip(antes, q)) < 0:
                    q.negate()
                v = list(q)
            elif canal == "rotation_axis_angle":
                eje, a = q.to_axis_angle()
                v = [a, *eje]
            else:
                v = list(q.to_euler(p.rotation_mode))
            for r, xs in ((canal, v), ("location", list(l))):
                for i, x in enumerate(xs):
                    f = cb.get(('pose.bones["%s"].%s' % (h, r), i))
                    if f is None:
                        if r == "location":
                            continue
                        f = cb['pose.bones["%s"].%s' % (h, r), i] = bb.fcurves.new('pose.bones["%s"].%s' % (h, r), index=i, group_name=h)
                    f.keyframe_points.insert(t, float(x), options={"FAST"})
    for f in cb.values():
        f.update()
    return True


def _retoque_del_agarre(b, d, V, H):
    """Si la mano o los dedos del agarre se movieron a mano, eso es lo que vale en todo el bloque."""
    l, h = d["lado"], ZONAS[b.zona][0]
    j = V.e.id["hand_" + l]
    peor, dedos = (0.0, None), (0.0, None)
    otro = Actor(b.a_quien, _bolsa(*_viva(b.a_quien)))
    antes = _guardadas(b.a_quien)[1]
    otro_h = Actor(b.a_quien, _bolsa(antes, _viva(b.a_quien)[1])) if antes else otro
    for t in range(b.desde, b.hasta + 1):
        Xv, Xh = (_rel(yo.huesos_de(t, el)[el.R.id[h]], *(m[j] for m in yo.fk(t))) for yo, el in ((V, otro), (H, otro_h)))
        x = float(np.linalg.norm(Xv[:3, 3] - Xh[:3, 3])) / .012 + float(np.linalg.norm(C.log_rot((Xh[:3, :3].T @ Xv[:3, :3])[None])[0])) / .07
        # si lo que se movio es el otro cuerpo, no es un retoque de la mano
        mia = max(float(np.linalg.norm(V.fk(t)[1][j] - H.fk(t)[1][j])) / .012, float(np.linalg.norm(C.log_rot((V.fk(t)[0][j].T @ H.fk(t)[0][j])[None])[0])) / .07)
        if min(x, mia) > max(1.0, peor[0]):
            peor = (min(x, mia), Xv)
        gv, gh = V.giros_dedos(t, l), H.giros_dedos(t, l)
        y = max(float(np.abs(gv[n] - gh[n]).max()) for n in gv)
        if y > max(.04, dedos[0]):
            dedos = (y, gv)
    if peor[1] is not None:
        d["rel"] = np.round(peor[1], 6).tolist()
    if dedos[1] is not None:
        d["dedos"] = {n: np.round(g, 6).tolist() for n, g in dedos[1].items()}
    if peor[1] is not None or dedos[1] is not None:
        d["a_mano"] = True
        b.datos = json.dumps(d, separators=(",", ":"))


def _escribir(actor):
    """Guarda en la accion viva lo que calcularon los bloques. Una clave por cuadro."""
    arm, R = actor.arm, actor.R
    ac, ident = _viva(arm)
    bolsa, ts = _bolsa(ac, ident), sorted(set(actor.nuevo) | set(actor.dedos))
    if not ts:
        return []
    # antes y despues de cada tramo va una clave de la animacion base: si no hay claves cerca, el cuerpo igual vuelve a su pose
    puntas = [x for a, b in zip([-10 ** 6, *ts], [*ts, 10 ** 6]) if b - a > 2 * CIERRE for x in (a + CIERRE, b - CIERRE)][1:-1]
    ts = sorted({*ts, *puntas})
    cv, X = _curvas(bolsa), [actor.canales(t) for t in ts]
    huesos = list(actor.e.nombres) + sorted({n for d in actor.dedos.values() for n in d})
    dentro = set(ts)

    def poner(ruta, i, v, grupo):
        f = cv.get((ruta, i))
        if f is None:
            f = cv[ruta, i] = bolsa.fcurves.new(ruta, index=i, group_name=grupo)
        n, x = _leer_claves(f)
        q = np.array([round(float(t)) not in dentro for t in x["co"][::2]], bool) if n else np.zeros(0, bool)
        m = len(ts)
        co = np.stack([np.array(ts, np.float32), np.asarray(v, np.float32)], 1)
        nuevo = {"co": co, "handle_left": co - (.33, 0), "handle_right": co + (.33, 0), "interpolation": np.full(m, 2, np.int32),
                 "handle_left_type": np.full(m, 4, np.int32), "handle_right_type": np.full(m, 4, np.int32), "easing": np.zeros(m, np.int32)}
        z = {}
        for c in x:
            w = 2 if c in ("co", "handle_left", "handle_right") else 1
            z[c] = np.concatenate([x[c].reshape(-1, w)[q], nuevo[c].reshape(-1, w).astype(x[c].dtype)])
        o = np.argsort(z["co"][:, 0], kind="stable")
        _poner_claves(f, len(o), {c: y[o].ravel() for c, y in z.items()})

    for h in huesos:
        p, i = arm.pose.bones[h], R.id[h]
        qs = C.mat_quat(np.array([B[i] for B, _L in X]))
        if p.rotation_mode == "QUATERNION":
            ruta = 'pose.bones["%s"].rotation_quaternion' % h
            f = [cv.get((ruta, k)) for k in range(4)]
            ant = np.array([x.evaluate(ts[0] - 1) for x in f]) if all(f) else qs[0]
            for q in qs:                                # mismo signo que el cuadro de antes: no da la vuelta larga
                if q @ ant < 0:
                    q *= -1
                ant = q
            for k in range(4):
                poner(ruta, k, qs[:, k], h)
        elif p.rotation_mode == "AXIS_ANGLE":
            v = np.array([(a, *eje) for eje, a in (Quaternion(q).to_axis_angle() for q in qs)])
            for k in range(4):
                poner('pose.bones["%s"].rotation_axis_angle' % h, k, v[:, k], h)
        else:
            v, ant = [], None
            for q in qs:
                ant = Quaternion(q).to_euler(p.rotation_mode, ant) if ant else Quaternion(q).to_euler(p.rotation_mode)
                v.append(tuple(ant))
            for k in range(3):
                poner('pose.bones["%s"].rotation_euler' % h, k, np.array(v)[:, k], h)
    L = np.array([l[R.cadera] for _B, l in X])
    n = R.nombres[R.cadera]
    for k in range(3):
        poner('pose.bones["%s"].location' % n, k, L[:, k], n)
    # las puntas del tramo tambien se empalman suaves
    return ts


def asentar(escena):
    """Pasa a la base lo que se retoco a mano, sin calcular nada."""
    bs = bloques(escena)
    for o in [o for o in bpy.data.objects if o.type == "ARMATURE" and _guardadas(o)[0]]:
        if _absorber(o, [b for b in bs if b.quien == o]):
            ac, ident = _viva(o)
            _copiar(_bolsa(ac, ident), _bolsa(_guardadas(o)[1], ident))


PASOS = (1100, 32)
GUARDADO, CABEN = {}, 40                                     # bloques ya calculados: {huella: resultado}


def _huella(q, yo, el, fps, tienen=()):
    """Resume todo lo que entra en el calculo de un bloque. Si no cambio nada de esto, el resultado es el mismo."""
    d = q["datos"] if q["datos"].get("a_mano") else {}
    h = hashlib.blake2b(json.dumps([{k: v for k, v in q.items() if k != "datos"}, d, fps, yo.arm.name, el.arm.name, [(a.arm.name, l, b.arm.name, *r) for a, l, b, *r in tienen]], sort_keys=True).encode())
    for a in (yo, el):
        h.update(a.M.tobytes())
        for t in range(q["desde"] - LLEGA - 14, max(q["hasta"], q["desde"] + 1) + 2 * SUELTA + 15):
            respirar()
            for x in (*a.leer(t)[3], *a.nuevo.get(t, ())):
                h.update(np.ascontiguousarray(x).tobytes())
            for n, g in sorted(a.dedos.get(t, {}).items()):
                h.update(n.encode() + np.ascontiguousarray(g).tobytes())
    return h.hexdigest()


def _calcular(q, yo, el, fps, tienen, saber=None):
    """Calcula el bloque, o usa lo que ya estaba calculado si nada de lo suyo cambio. saber(si o no): si hay que calcularlo."""
    k = _huella(q, yo, el, fps, tienen)
    if saber:
        saber(k not in GUARDADO)
    if k not in GUARDADO:
        antes = [(dict(a.nuevo), {t: dict(d) for t, d in a.dedos.items()}) for a in (yo, el)]
        from .golpe import golpea
        r = golpea(q, yo, el, tienen) if q["tipo"] == "GOLPE" else agarra(q, yo, el, fps)
        cambios = []
        for a, (nuevo, dedos) in zip((yo, el), antes):
            cambios.append(({t: x for t, x in a.nuevo.items() if nuevo.get(t) is not x}, {t: dict(d) for t, d in a.dedos.items() if t not in dedos or any(dedos[t].get(n) is not g for n, g in d.items())}))
        while len(GUARDADO) >= CABEN:
            GUARDADO.pop(next(iter(GUARDADO)))
        GUARDADO[k] = (r, cambios)
    r, cambios = GUARDADO[k] = GUARDADO.pop(k)          # el ultimo usado queda al final
    for a, (nuevo, dedos) in zip((yo, el), cambios):
        a.nuevo.update(nuevo)
        for t, d in dedos.items():
            a.dedos[t] = dict(d)
        a._campos.clear()
    return r


def pasos_de(q):
    """Mas o menos cuantas veces respira el calculo de un bloque. Solo para mostrar el avance."""
    if q["tipo"] == "GOLPE":
        return 220 + 2 * max(4, q["hasta"] - q["desde"])
    return PASOS[0] + PASOS[1] * max(4, q["hasta"] - q["desde"])


class Obra:
    """Un calculo de toda la pelea en tres pasos: preparar, calcular (lo largo, no cambia nada en la escena) y terminar."""

    def __init__(self, escena):
        self.escena, self.error, self.salida, self.va = escena, "", [], 0
        asentar(escena)
        self.bs = bloques(escena)
        self.usan = {o for b in self.bs for o in (b.quien, b.a_quien)}
        self.antes = {o for o in bpy.data.objects if o.type == "ARMATURE" and _guardadas(o)[0]}
        for o in self.usan:
            if _viva(o)[0] is None:
                self.error = "sin animacion: " + o.name
                return
        for o in self.usan:
            _guardar(o)
        self.actores = {o: Actor(o, _bolsa(_guardadas(o)[0], _viva(o)[1])) for o in self.usan}
        self.qs = [{"tipo": b.tipo, "donde": b.donde, "forma": b.forma, "fuerza": b.fuerza / 100, "aguante": b.aguante / 100, "desde": b.desde, "hasta": b.hasta, "zona": b.zona, "mano": {"IZQ": "l", "DER": "r"}.get(b.mano, ""), "voluntad": b.voluntad / 100,
                    "giro": b.giro, "altura": b.altura / 100, "jala": b.jala / 100, "datos": json.loads(b.datos) if b.datos else {}} for b in self.bs]
        self.parejas = [(self.actores[b.quien], self.actores[b.a_quien]) for b in self.bs]
        self.fps = escena.render.fps / escena.render.fps_base

        self.pesos = [pasos_de(q) if b.pendiente or not GUARDADO else 0 for b, q in zip(self.bs, self.qs)]

    def calcular(self):
        tienen = []                                         # manos que agarran: un golpe no las suelta
        for self.va, (q, (yo, el)) in enumerate(zip(self.qs, self.parejas)):
            def saber(falta, i=self.va, q=q):
                self.pesos[i] = pasos_de(q) if falta else 0
            r = _calcular(q, yo, el, self.fps, tienen, saber)
            self.salida.append(r)
            if q["tipo"] == "AGARRA":
                tienen.append((yo, r[0]["lado"], el, ZONAS[q["zona"]][0], q["desde"], q["hasta"], True))
                tienen += [(el, l, yo, h, llega, q["hasta"], False) for l, h, llega in r[3]]

    def avance(self, pasos):
        """De 0 a 1. pasos: cuantas veces respiro desde que empezo el bloque de ahora."""
        if not self.qs:
            return 0.0
        p = self.pesos[self.va]
        return (sum(self.pesos[:self.va]) + min(pasos, .98 * p)) / max(sum(self.pesos), 1)

    def terminar(self):
        """Escribe el resultado. Devuelve los avisos de cada bloque: [(nombre, aviso)]."""
        avisos = []
        for o in self.usan | self.antes:
            ac, ident = _viva(o)
            _copiar(_bolsa(_guardadas(o)[0], ident), _bolsa(ac, ident))
        for o in self.antes - self.usan:                # ya no quedan bloques: la animacion vuelve a ser una sola
            ac, _i = _viva(o)
            ac.pop(HECHA + "_cuadros", None)
            _soltar_guardadas(o)
        for b, (datos, av, _tramo, _n) in zip(self.bs, self.salida):
            b.datos = json.dumps(datos, separators=(",", ":"))
            b.pendiente = False
            b.lejos = "lejos" in av
            avisos += [(b.name, x) for x in av]
        for o, a in self.actores.items():
            ts = _escribir(a)
            ac, ident = _viva(o)
            ac[HECHA + "_cuadros"] = json.dumps(ts)
            _copiar(_bolsa(ac, ident), _bolsa(_guardadas(o)[1], ident))
        return avisos


def recalcular(escena):
    """Vuelve a hacer toda la pelea de una vez, desde la animacion guardada. Devuelve los avisos de cada bloque."""
    o = Obra(escena)
    if o.error:
        return [("", o.error)]
    o.calcular()
    return o.terminar()
