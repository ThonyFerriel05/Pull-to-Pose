"""Manos sobre el otro cuerpo: no lo atraviesan. Resbalan por la piel, o la agarran cerrando los dedos."""
import math
import numpy as np
from mathutils import Quaternion
from . import cuerpo as C, puente, reparto, choque
from .arrastre import MIEMBROS, TRONCO, quieto

AIRE = .002             # metros entre la mano y la piel
MEMORIA = {}


class Piel(choque.Rival):
    """La misma piel del choque, con mas detalle."""
    CELDA = .03
    MUESTRAS = 18000


def piel_de(arm):
    clave = (arm.name, arm.data.name, len(arm.data.bones), tuple((o.name, len(o.data.vertices)) for o in choque.mallas(arm)))
    if clave not in MEMORIA:
        MEMORIA.clear()
        MEMORIA[clave] = Piel(arm)
    return MEMORIA[clave]


class Campo:
    """La piel del otro en un cuadro, vista desde el personaje que se posa."""

    def __init__(self, arm, otro, base):
        R = piel_de(otro)
        M = np.array(arm.matrix_world.inverted() @ otro.matrix_world)
        G = R.pose(base, np.zeros((R.n + 1, 3)))
        V, N = R.piel(G)
        self.huesos, self.parte = M @ G, R.Bw[:, 0]
        self.V = V @ M[:3, :3].T + M[:3, 3]
        N = N @ np.linalg.inv(M[:3, :3])
        self.N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
        self.suave = 2 * (.018 * R.talla * abs(np.linalg.det(M[:3, :3])) ** (1 / 3)) ** 2

    def cerca(self, c, radio):
        """Solo la piel que queda a menos de radio de c, para ir mas rapido."""
        r = Campo.__new__(Campo)
        q = ((self.V - c) ** 2).sum(1) < radio * radio
        r.V, r.N, r.suave, r.huesos, r.parte = self.V[q], self.N[q], self.suave, self.huesos, self.parte[q]
        return r

    def mide(self, P):
        """Distancia a la piel de cada punto (negativa = adentro) y hacia donde se sale."""
        if len(self.V) < 8:
            return np.full(len(P), 9.0), np.tile([0.0, 0.0, 1.0], (len(P), 1))
        o = self.V.mean(0)
        P, V = P - o, self.V - o
        d2 = (P * P).sum(1)[:, None] + (V * V).sum(1)[None] - 2 * P @ V.T
        q = np.argpartition(d2, 6, axis=1)[:, :6]
        c = np.maximum(np.take_along_axis(d2, q, 1), 0)
        w = np.exp(-(c - c.min(1, keepdims=True)) / self.suave)
        w /= w.sum(1, keepdims=True)
        n = np.einsum("sk,ski->si", w, self.N[q])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        plano = ((P - np.einsum("sk,ski->si", w, V[q])) * n).sum(1)
        lejos = np.sqrt(c.min(1))
        return np.where(plano < 0, plano, np.maximum(plano, lejos - .012)), n


# ---------------------------------------------------------------- la mano
def _giro_a(a, b):
    """Giro mas corto que lleva la direccion a hasta b, como vector."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    return v / (s + 1e-12) * math.atan2(s, c)


class Mano:
    """Forma de una mano: puntos de su malla repartidos en la palma y en cada hueso de los dedos."""

    def __init__(self, arm, lado):
        bs = arm.data.bones
        self.hueso = "hand_" + lado
        self.lado = lado
        h = bs[self.hueso]
        self.dedos = []                                 # cadenas de nombres
        rigidos = [self.hueso]
        def baja(b):
            if "metacarpal" in b.name:
                rigidos.append(b.name)
                for x in b.children:
                    baja(x)
            elif b.name.split("_")[0] in ("index", "middle", "ring", "pinky", "thumb"):
                r = []
                while b:
                    r.append(b.name)
                    b = b.children[0] if b.children else None
                self.dedos.append(r)
        for x in h.children:
            baja(x)
        rest = {n: np.array(bs[n].matrix_local) for n in rigidos + [n for d in self.dedos for n in d]}
        self.hay = {}
        for d in self.dedos:
            p = bs[d[0]].parent.name
            for n in d:
                self.hay[n] = np.linalg.inv(rest[p]) @ rest[n]
                p = n
        self.base = {d[0]: np.linalg.inv(rest[self.hueso]) @ rest[bs[d[0]].parent.name] for d in self.dedos}
        self.metacarpos = [n for n in rigidos if n != self.hueso]
        self.largo = {n: bs[n].length for n in rest}
        # puntos de la malla
        self.puntos = {}
        azar = np.random.default_rng(2)
        juntos = {n: [] for n in rest}
        for o in choque.mallas(arm):
            M = np.array(arm.matrix_world.inverted() @ o.matrix_world)
            g = {x.index: x.name for x in o.vertex_groups if x.name in rest}
            if not g:
                continue
            for v in o.data.vertices:
                m = max(v.groups, key=lambda x: x.weight, default=None)
                if m is not None and m.group in g and m.weight > .5:
                    juntos[g[m.group]].append((M @ np.array((*v.co, 1.0)))[:3])
        Mi = np.linalg.inv(rest[self.hueso])
        palma = np.array([p for n in rigidos for p in juntos[n]]).reshape(-1, 3)
        # sin la muneca: ahi manda el antebrazo
        L = palma @ Mi[:3, :3].T + Mi[:3, 3]
        L = L[(L[:, 1] > .1 * h.length) & (np.linalg.norm(L, axis=1) < 1.6 * h.length)]        # sin puas ni muneca
        self.palma = self._pocos(L, 60, azar)
        for d in self.dedos:
            for n in d:
                p = np.array(juntos[n]).reshape(-1, 3)
                I = np.linalg.inv(rest[n])
                p = p @ I[:3, :3].T + I[:3, 3] if len(p) else np.array([[0, .5 * self.largo[n], 0], [0, self.largo[n], 0]])
                self.puntos[n] = self._pocos(p, 16, azar)
        # la raiz de cada dedo va con la palma: si queda adentro, el dedo no tiene por donde salir
        for d in self.dedos:
            L = self.base[d[0]] @ self.hay[d[0]]
            p = self.puntos[d[0]]
            p = p[p[:, 1] < .45 * self.largo[d[0]]]
            self.palma = np.concatenate([self.palma, p @ L[:3, :3].T + L[:3, 3]])
        # hacia donde mira la palma: perpendicular a los nudillos, del lado del pulgar
        nud = [Mi @ rest[d[0]][:, 3] for d in self.dedos if not d[0].startswith("thumb")]
        a, b = nud[0][:3], nud[-1][:3]
        n = np.cross((a + b) / 2, a - b)
        n /= np.linalg.norm(n) + 1e-12
        pul = [d for d in self.dedos if d[0].startswith("thumb")]
        if pul:
            p = Mi @ rest[pul[0][-1]] @ np.array((0, self.largo[pul[0][-1]], 0, 1))
            if (p[:3] - (a + b) / 4) @ n < 0:
                n = -n
        self.cara = n
        self.fino = 14
        self._hacer_molde()
        self.radio_palma = float(np.linalg.norm(self.molde, axis=1).max())
        self.radio = float(np.linalg.norm(self.palma, axis=1).max()) + max(sum(self.largo[n] for n in d) for d in self.dedos) + .06

    def aligerar(self):
        """Menos puntos, para calcular mientras se mueve el mouse."""
        self.palma = self._pocos(self.palma, 26, np.random.default_rng(3))
        self.puntos = {n: self._pocos(p, 9, np.random.default_rng(3)) for n, p in self.puntos.items()}
        self.fino = 9
        self._hacer_molde()
        self.molde = np.concatenate([self.palma[:16], self._pocos(self.molde[len(self.palma):], 26, np.random.default_rng(3))])

    @staticmethod
    def _pocos(p, n, azar):
        """n puntos bien repartidos."""
        if len(p) <= n:
            return p
        q = [int(azar.integers(len(p)))]
        d = ((p - p[q[0]]) ** 2).sum(1)
        for _ in range(n - 1):
            q.append(int(d.argmax()))
            d = np.minimum(d, ((p - p[q[-1]]) ** 2).sum(1))
        return p[q]

    def leer(self, arm):
        """Giros propios de los dedos (y metacarpos) ahora."""
        return {n: np.array(puente.quat_de(arm.pose.bones[n]).to_matrix()) for d in self.dedos for n in d} | \
               {n: np.array(puente.quat_de(arm.pose.bones[n]).to_matrix()) for n in self.metacarpos}

    def _raices(self, arm_R, arm_p, G):
        """Matriz de la que cuelga cada dedo."""
        r = {}
        for d in self.dedos:
            B = self.base[d[0]].copy()
            r[d[0]] = (arm_R @ B[:3, :3], arm_p + arm_R @ B[:3, 3])
        return r

    # ---- acomodar
    def sacar(self, campo, R, p, permiso=0.0, tope=.14, espalda=.5, vueltas=10):
        """Cuanto hay que correr la mano para que la palma quede afuera. Sale hacia su dorso, como una mano de verdad."""
        P = self.molde @ R.T + p
        dorso = -(R @ self.cara)
        d = np.zeros(3)
        for _ in range(vueltas):
            s, n = campo.mide(P + d)
            h = AIRE - s - permiso
            k = float(h.max())
            if k <= 5e-4:
                break
            w = np.maximum(h, 0) * ((n @ dorso > -.3) if espalda else 1)
            u = (w[:, None] * n).sum(0) / (w.sum() + 1e-9) + espalda * dorso
            u /= np.linalg.norm(u) + 1e-9
            q = h > .3 * k
            d = d + u * min(.03, float((h[q] / np.clip(n[q] @ u, .4, 1)).max()))
        x = np.linalg.norm(d)
        return d * min(1.0, tope / max(x, 1e-9))

    def encarar(self, campo, R, p, cuanto=.8, tope=.6, rodar=2.0):
        """Giro (como vector) para que la palma mire a la piel que tiene cerca. Primero rueda el antebrazo, despues dobla la muneca."""
        nada = np.zeros(3)
        s, n = campo.mide(self.molde @ R.T + p)
        w = np.clip(1 - np.maximum(s, 0) / .09, 0, 1)
        if w.sum() < 1e-3:
            return nada
        u = (w[:, None] * n).sum(0)
        x = np.linalg.norm(u)
        if x < 1e-6:
            return nada
        u, fuerza, y = -u / x, min(1.0, 1.6 * float(w.max())), R[:, 1]
        c, v = R @ self.cara, nada
        a, b = c - (c @ y) * y, u - (u @ y) * y
        if np.linalg.norm(b) > .25:                     # si la piel queda justo en la punta de los dedos no hay para que rodar
            t = math.atan2(float(np.cross(a, b) @ y), float(a @ b))
            v = y * max(-rodar, min(rodar, t)) * fuerza * min(1.0, (np.linalg.norm(b) - .25) / .3)
        R1 = C.exp_rot(v[None])[0]
        q = _giro_a(R1 @ c, u) * cuanto * fuerza
        q = q * min(1.0, tope / max(np.linalg.norm(q), 1e-9))
        return C.log_rot((C.exp_rot(q[None])[0] @ R1)[None])[0]

    def acercar(self, campo, R, p, alcance=.09):
        """Si la mano quedo cerca pero sin tocar, cuanto le falta para apoyarse."""
        s, n = campo.mide(self.palma @ R.T + p)
        g = float(s.min()) - AIRE
        if g <= 0 or g > alcance:
            return np.zeros(3)
        w = np.exp(-(s - s.min()) / .01)
        u = (w[:, None] * n).sum(0)
        x = g / alcance
        return -u / (np.linalg.norm(u) + 1e-9) * g * (1 - x * x * (3 - 2 * x))

    ABRE, REPOSO, CIERRA = (.02, .10, .06), (.55, .75, .5), (1.4, 1.6, 1.2)         # doblez minimo, comodo y maximo de cada tramo

    def _ejes_dedo(self, d, R, Rp):
        cara = R @ self.cara
        y0 = Rp @ self.hay[d[0]][:3, 1]                 # para donde sale el dedo cuando esta recto
        y0 = y0 - (y0 @ cara) * cara
        eje = np.cross(y0, cara)                        # girar en + cierra
        return y0 / (np.linalg.norm(y0) + 1e-9), eje / (np.linalg.norm(eje) + 1e-9)

    def _hacer_molde(self):
        """La mano abierta y apenas curva: con esa forma se busca lugar sobre la piel, y recien despues se cierran los dedos."""
        R, r = np.eye(3), [self.palma]
        for d in self.dedos:
            L = self.base[d[0]]
            Rp, pp = L[:3, :3], L[:3, 3]
            yp, eje = self._ejes_dedo(d, R, Rp)
            for k, n in enumerate(d):
                Lh = self.hay[n]
                pp, Rj = pp + Rp @ Lh[:3, 3], Rp @ Lh[:3, :3]
                if not d[0].startswith("thumb"):
                    y = Rj[:, 1]
                    f = math.atan2(float(np.cross(yp, y) @ eje), float(yp @ y))
                    Rj = C.exp_rot((eje * (self.ABRE[min(k, 2)] + .06 - f))[None])[0] @ Rj
                    r.append(self.puntos[n] @ Rj.T + pp)
                Rp, yp = Rj, Rj[:, 1]
        self.molde = np.concatenate(r)

    def dedos_a_la_piel(self, campo, R, p, G, cerrar, permiso=0.0):
        """Cada tramo del dedo parte abierto y se cierra hasta tocar la piel. Nunca se dobla para atras.
        Si agarra (cerrar > 0) y no llega a tocar, queda curvo y no estirado. Devuelve giros nuevos y puntas que tocan."""
        G, toca = dict(G), []
        raiz = self._raices(R, p, G)
        for d in self.dedos:
            Rp, pp = raiz[d[0]]
            yp, eje = self._ejes_dedo(d, R, Rp)
            pulgar = d[0].startswith("thumb")
            for k, n in enumerate(d):
                L, kk = self.hay[n], min(k, 2)
                pj, Rj0 = pp + Rp @ L[:3, 3], Rp @ L[:3, :3]
                Rj = Rj0 @ G[n]
                y = Rj[:, 1]
                doblado = math.atan2(float(np.cross(yp, y) @ eje), float(yp @ y))
                def hondos(va):
                    Ra = C.exp_rot(eje[None] * np.asarray(va, float)[:, None]) @ Rj
                    P = np.einsum("nij,kj->nki", Ra, self.puntos[n]) + pj
                    return (AIRE - permiso - campo.mide(P.reshape(-1, 3))[0]).reshape(len(P), -1).max(1)
                de_costado = False
                if pulgar:                              # el pulgar no envuelve: se corre lo minimo desde como estaba
                    va = np.linspace(-max(0.0, doblado + .3), .7, self.fino)
                    va = np.concatenate([[0.0], va[np.argsort(np.abs(va), kind="stable")]])
                    hs = hondos(va)
                    libre = np.flatnonzero(hs <= 1e-3)
                    a = float(va[libre[0]]) if len(libre) else float(va[int(np.argmin(hs))])
                    de_costado = len(libre) == 0
                else:
                    lo_, hi_ = self.ABRE[kk] - doblado, max(self.CIERRA[kk] - doblado, self.ABRE[kk] - doblado + .1) if cerrar else max(0.0, self.ABRE[kk] - doblado + .02)
                    va = np.linspace(lo_, hi_, self.fino + 2)
                    hs = hondos(va)
                    i = next((i for i, h in enumerate(hs) if h > 1e-3), None)
                    if i == 0:
                        a, de_costado = lo_, hs[0] > .006
                    else:
                        a = hi_
                        if i is not None:
                            lo, hi = va[i - 1], va[i]
                            for _ in range(4 if self.fino > 9 else 3):
                                m = (lo + hi) / 2
                                lo, hi = (m, hi) if hondos([m])[0] <= 1e-3 else (lo, m)
                            a = float(lo)
                        if cerrar:                      # lo que tendria que cerrarse mucho para tocar se queda en la curva comoda
                            f, c = a + doblado, self.REPOSO[kk]
                            if f > c:
                                x = (f - c) / (self.CIERRA[kk] - c)
                                a = c + (f - c) * (1 - x * x * (3 - 2 * x)) - doblado
                Rj = C.exp_rot((eje * a)[None])[0] @ Rj
                if de_costado:                          # no hay lugar: se aparta de costado, poco
                    falta = .35
                    for _ in range(5):
                        P = self.puntos[n] @ Rj.T
                        s, nn = campo.mide(P + pj)
                        h = AIRE - permiso - s
                        q = int(h.argmax())
                        ej2 = np.cross(P[q], nn[q])
                        x = np.linalg.norm(ej2)
                        if h[q] <= 1e-3 or x < 1e-4 or falta <= 0:
                            break
                        g = min(.2, falta, h[q] / x)
                        Rj = C.exp_rot((ej2 / x * g)[None])[0] @ Rj
                        falta -= g
                G[n] = Rj0.T @ Rj
                Rp, pp, yp = Rj, pj, Rj[:, 1]
            if not pulgar:
                self._levantar(campo, d, raiz[d[0]], self._ejes_dedo(d, R, raiz[d[0]][0])[1], G, permiso)
        return G, self.tocan(campo, R, p, G)

    def _levantar(self, campo, d, raiz, eje, G, permiso):
        """Si la punta todavia entra, se levanta el dedo entero desde el nudillo: ahi si se puede estirar un poco para atras."""
        L = self.hay[d[0]]
        pj, Rj0 = raiz[1] + raiz[0] @ L[:3, 3], raiz[0] @ L[:3, :3]
        Rj, P, M = Rj0 @ G[d[0]], [self.puntos[d[0]]], np.eye(4)
        for n in d[1:]:
            g = np.eye(4)
            g[:3, :3] = G[n]
            M = M @ self.hay[n] @ g
            P.append(self.puntos[n] @ M[:3, :3].T + M[:3, 3])
        P = np.concatenate(P)
        va = np.linspace(0, -.6, 7)
        Ra = C.exp_rot(eje[None] * va[:, None]) @ Rj
        hs = (AIRE - permiso - campo.mide((np.einsum("nij,kj->nki", Ra, P) + pj).reshape(-1, 3))[0]).reshape(len(va), -1).max(1)
        if hs[0] <= .002:
            return
        i = next((i for i, h in enumerate(hs) if h <= .001), None)
        if i is None:
            a = va[int(hs.argmin())]
        else:                                           # entre dos muestras, a ojo de buen cubero
            a = va[i - 1] + (va[i] - va[i - 1]) * min(1.0, (hs[i - 1] - .001) / max(hs[i - 1] - hs[i], 1e-9))
        G[d[0]] = Rj0.T @ C.exp_rot((eje * a)[None])[0] @ Rj

    def tocan(self, campo, R, p, G):
        """Puntas de los dedos que estan apoyadas."""
        r, raiz = [], self._raices(R, p, G)
        for d in self.dedos:
            Rp, pp = raiz[d[0]]
            for n in d:
                L = self.hay[n]
                pp, Rp = pp + Rp @ L[:3, 3], Rp @ L[:3, :3] @ G[n]
            P = self.puntos[d[-1]] @ Rp.T + pp
            s, _n = campo.mide(P)
            if s.min() < .012:
                r.append(tuple(P[int(s.argmin())]))
        return r

    # ---- como agarra una mano de verdad (radianes; de estudios de anatomia y de movimiento, ver README)
    TOPE = (1.45, 1.80, 1.18)                           # nudillo, medio y punta: lo mas que se doblan
    COMODA = {"index": (.45, .70), "middle": (.55, .80), "ring": (.62, .85), "pinky": (.70, .85)}      # si no llega a tocar
    PUNTA = {"index": .75, "middle": .72, "ring": .66, "pinky": .60}         # la punta acompana al tramo del medio
    PULGAR = ((.95, .55), (.75, .30), (.95, .40))       # tope y comodo: rueda hacia la palma, y despues se dobla

    def _lateral(self, R, y0, cara):
        """Cuanto se abre un dedo hacia el costado respecto al medio de la mano."""
        ym = np.zeros(3)
        for d in self.dedos:
            if not d[0].startswith("thumb"):
                ym += R @ self.base[d[0]][:3, :3] @ self.hay[d[0]][:3, 1]
        ym -= (ym @ cara) * cara
        return math.atan2(float(np.cross(ym, y0) @ cara), float(ym @ y0))

    def abierta(self):
        """La mano que se prepara: dedos casi rectos y separados, pulgar afuera."""
        R, G = np.eye(3), {}
        for d in self.dedos:
            Rp = self.base[d[0]][:3, :3]
            if d[0].startswith("thumb"):
                y, t = np.array([0.0, 1.0, 0.0]), Rp @ self.hay[d[0]][:3, 1]
                eje = y * (1 if np.cross(y, t) @ self.cara > 0 else -1)
                for k, n in enumerate(d):
                    Rj0 = Rp @ self.hay[n][:3, :3]
                    Rj = C.exp_rot((eje * .12)[None])[0] @ Rj0 if k == 0 else Rj0
                    G[n], Rp = Rj0.T @ Rj, Rj
                continue
            yp, eje = self._ejes_dedo(d, R, Rp)
            gira = C.exp_rot((self.cara * self._lateral(R, yp, self.cara) * .7)[None])[0]
            yp, eje = gira @ yp, gira @ eje
            for k, n in enumerate(d):
                Rj0 = Rp @ self.hay[n][:3, :3]
                Rj = gira @ Rj0 if k == 0 else Rj0
                y = Rj[:, 1]
                f = math.atan2(float(np.cross(yp, y) @ eje), float(yp @ y))
                Rj = C.exp_rot((eje * ((.05, .22, .12)[min(k, 2)] - f))[None])[0] @ Rj
                G[n], Rp, yp = Rj0.T @ Rj, Rj, Rj[:, 1]
        return G

    def agarrar(self, campo, R, p):
        """Cierra la mano sobre lo que tiene adelante: los dedos primero, y el pulgar del otro lado, como una pinza."""
        G, propios, cara = {}, [], R @ self.cara
        n_bis = 4 if self.fino > 9 else 3
        def busca(puntos, pj, Rb, eje, desde, hasta, otros=None):
            """Angulo en el que toca, entre desde y hasta. None si no llega."""
            def hondos(va):
                Ra = C.exp_rot(eje[None] * np.asarray(va, float)[:, None]) @ Rb
                P = np.einsum("nij,kj->nki", Ra, puntos) + pj
                h = AIRE - campo.mide(P.reshape(-1, 3))[0]
                if otros is not None:
                    q = P.reshape(-1, 3)
                    h = np.maximum(h, .005 - np.sqrt(((q[:, None] - otros[None]) ** 2).sum(2).min(1)))
                return h.reshape(len(P), -1).max(1)
            va = np.linspace(desde, hasta, self.fino + 2)
            hs = hondos(va)
            i = next((i for i, h in enumerate(hs) if h > 1e-3), None)
            if i is None:
                return None
            if i == 0:
                return desde
            lo, hi = va[i - 1], va[i]
            for _ in range(n_bis):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if hondos([m])[0] <= 1e-3 else (lo, m)
            return float(lo)
        def comodo(f, c, tope):
            """Lo que tendria que cerrarse demasiado para tocar se queda en la curva comoda, sin saltos entre un caso y otro."""
            if f is None:
                return c
            if f <= c:
                return f
            return c + (f - c) * (1 - _s(((f - c) / (tope - c) - .7) / .3))
        raiz = self._raices(R, p, G)
        largos = [d for d in self.dedos if not d[0].startswith("thumb")]
        for d in largos:
            tipo, garra = d[0].split("_")[0], len(d) == 2         # con dos tramos es una garra: engancha mas
            Rp, pp = raiz[d[0]]
            yp, eje = self._ejes_dedo(d, R, Rp)
            gira = C.exp_rot((-cara * self._lateral(R, yp, cara) * .55)[None])[0]        # al cerrar, los dedos se juntan
            yp, eje, medio = gira @ yp, gira @ eje, 0.0
            for k, n in enumerate(d):
                L = self.hay[n]
                pj, Rj0 = pp + Rp @ L[:3, 3], Rp @ L[:3, :3]
                Rb = gira @ Rj0 if k == 0 else Rj0
                y = Rb[:, 1]
                f0 = math.atan2(float(np.cross(yp, y) @ eje), float(yp @ y))
                kk = min(k, 2)
                if kk < 2:
                    c = busca(self.puntos[n], pj, Rb, eje, self.ABRE[kk] - f0, self.TOPE[kk] - f0)
                    como = self.COMODA.get(tipo, (.55, .8))[kk] + (.3 if garra and kk else 0)
                    f = comodo(None if c is None else c + f0, como, self.TOPE[kk])
                    medio = f
                else:                                   # la punta no se dobla sola: sigue al tramo del medio
                    quiere = min(self.TOPE[2], medio * self.PUNTA.get(tipo, .7))
                    c = busca(self.puntos[n], pj, Rb, eje, self.ABRE[2] - f0, max(quiere, self.ABRE[2] + .02) - f0)
                    f = quiere if c is None else c + f0
                Rj = C.exp_rot((eje * (f - f0))[None])[0] @ Rb
                G[n] = Rj0.T @ Rj
                propios.append(self.puntos[n] @ Rj.T + pj)
                Rp, pp, yp = Rj, pj, Rj[:, 1]
        for d in self.dedos:
            if not d[0].startswith("thumb"):
                continue
            Rp, pp = raiz[d[0]]
            nud = np.mean([(self.base[x[0]] @ self.hay[x[0]])[:3, 3] for x in largos], axis=0)
            frente = p + R @ (nud * .95) + cara * .4 * np.linalg.norm(nud)          # adonde se cierran los otros dedos
            otros = np.concatenate(propios)
            for k, n in enumerate(d):
                L, kk = self.hay[n], min(k, 2)
                pj, Rj0 = pp + Rp @ L[:3, 3], Rp @ L[:3, :3]
                # al rodar o doblar un tramo, los que siguen van con el
                P, M = [self.puntos[n]], np.eye(4)
                for x in d[k + 1:]:
                    M = M @ self.hay[x]
                    P.append(self.puntos[x] @ M[:3, :3].T + M[:3, 3])
                P = np.concatenate(P)
                if k == 0:
                    eje = R[:, 1] * (1 if np.cross(R[:, 1], Rj0[:, 1]) @ cara > 0 else -1)
                else:
                    eje = np.cross(Rj0[:, 1], frente - pj)
                    x = np.linalg.norm(eje)
                    if x < 1e-6:
                        G[n] = np.eye(3)
                        Rp, pp = Rj0, pj
                        continue
                    eje = eje / x
                tope, c0 = self.PULGAR[kk]
                a = comodo(busca(P, pj, Rj0, eje, -.3 if k == 0 else -.1, tope, otros), c0, tope)
                Rj = C.exp_rot((eje * a)[None])[0] @ Rj0
                G[n] = Rj0.T @ Rj
                Rp, pp = Rj, pj
        return G


def _entre(Ga, Gb, w):
    """Formas de mano intermedias: w=0 es Ga, w=1 es Gb."""
    if w <= 0:
        return dict(Ga)
    return {n: g @ C.exp_rot(C.log_rot((g.T @ Gb[n])[None]) * min(w, 1.0))[0] if n in Gb else g for n, g in Ga.items()}


def _s(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _apertura(ts, toca):
    """Cuanto se abre la mano en cada cuadro. Al ir a agarrar se abre del todo cerca de los dos tercios del camino y recien
    despues cierra; al soltar se abre un momento."""
    o, dentro = np.zeros(len(ts)), toca > .5
    for i in range(1, len(ts)):
        if dentro[i] and not dentro[i - 1]:             # llega
            k = i - 1
            while k >= 0 and not dentro[k]:
                k -= 1
            n = min(14, ts[i] - ts[k + 1])
            if n < 3:
                continue
            for q in range(k + 1, i):
                u = 1 - (ts[i] - ts[q]) / n
                if u > 0:
                    o[q] = max(o[q], _s(u / .67) if u < .67 else 1 - .35 * _s((u - .67) / .33))
        elif dentro[i - 1] and not dentro[i]:           # suelta
            for q in range(i, len(ts)):
                u = (ts[q] - ts[i] + 1) / 9
                if u >= 1 or dentro[q]:
                    break
                o[q] = max(o[q], .75 * (_s(u / .35) if u < .35 else 1 - _s((u - .35) / .65)))
    return o


def _liso(X, ts, sigma):
    """Promedio suave en el tiempo (X: [cuadro, ...])."""
    ts = np.asarray(ts, float)
    W = np.exp(-(ts[:, None] - ts[None]) ** 2 / (2 * sigma ** 2))
    W /= W.sum(1, keepdims=True)
    return np.tensordot(W, X, 1)


def _prom_giros(Rs, W):
    """Promedio de giros con pesos. Rs [n,3,3], W [m,n] -> [m,3,3]."""
    U, _s, Vt = np.linalg.svd(np.tensordot(W, Rs, 1))
    U[:, :, 2] *= np.linalg.det(U @ Vt)[:, None]
    return U @ Vt


def _pegar(m, j, datos, k, ts, D, Q):
    """Mientras toca, la mano se queda en su lugar sobre el cuerpo que agarra, en vez de vibrar encima."""
    ts = np.asarray(ts, float)
    toca, votos = np.zeros(len(ts)), {}
    for i, d in enumerate(datos):
        c = d[4][k]
        if len(c.V) < 8:
            continue
        P = m.palma @ d[2][j].T + d[3][j]
        s, _n = c.mide(P)
        toca[i] = np.clip(1 - max(float(s.min()), 0) / .05, 0, 1)
        if toca[i] > 0:
            q = int(((c.V - P[int(s.argmin())]) ** 2).sum(1).argmin())
            votos[c.parte[q]] = votos.get(c.parte[q], 0) + toca[i]
    if not votos:
        return toca
    h = max(votos, key=votos.get)
    B = np.array([d[4][k].huesos[h] for d in datos])
    Br = B[:, :3, :3] / np.linalg.norm(B[:, :3, :3], axis=1, keepdims=True)
    p = np.array([d[3][j] for d in datos])
    R = np.array([d[2][j] for d in datos])
    pr, Rr = np.einsum("nji,nj->ni", Br, p - B[:, :3, 3]), np.swapaxes(Br, 1, 2) @ R
    W = np.exp(-(ts[:, None] - ts[None]) ** 2 / (2 * 3.5 ** 2)) * (toca[None] + 1e-6)
    W /= W.sum(1, keepdims=True)
    f = _liso(toca, ts, 1.5) * (toca > 0)
    D += (np.einsum("nij,nj->ni", Br, W @ pr - pr)) * f[:, None]
    Q += C.log_rot(Br @ _prom_giros(Rr, W) @ np.swapaxes(R, 1, 2)) * f[:, None]
    return f


def arreglar(arm, otro, ts, lados, cerrar=0.0, avisar=None, pesos=None):
    """Saca las manos del cuerpo del otro en los cuadros ts. Solo pone claves donde hizo falta. Devuelve cuantos cambio.
    pesos: cuanto cambia cada cuadro (1 si falta); con 0 se usa de guia pero no se toca."""
    e = puente.esqueleto(arm)
    manos = [Mano(arm, l) for l in lados]
    dn = [n for m in manos for d in m.dedos for n in d] + [n for m in manos for n in m.metacarpos]
    huesos, arriba = list(C.CUERPO) + dn, puente.ancestros(arm)
    cv, Rz = reparto.curvas(arm, huesos), piel_de(otro)
    co, ca = reparto.curvas(otro, Rz.nombres), reparto.curvas(arm, arriba)
    ahora = reparto.valores(arm, {}, huesos, 0)
    datos = []
    for t in ts:
        reparto.poner(arm, reparto.valores(arm, cv, huesos, t))
        Dr = puente.raiz(arm, reparto.valores(arm, ca, arriba, t))
        t0, B0 = puente.leer(arm, e, Dr)
        R, H = e.fk(t0, B0)
        campo = Campo(arm, otro, choque._base(otro, Rz, reparto.valores(otro, co, Rz.nombres, t)))
        datos.append((t0, B0, R, H, [campo.cerca(H[e.id[m.hueso]], m.radio + .08) for m in manos], [m.leer(arm) for m in manos], Dr))
        if avisar:
            avisar()
    cambio = 0
    D, Q, firmes = np.zeros((len(ts), len(manos), 3)), np.zeros((len(ts), len(manos), 3)), []
    # la palma mira a la piel; si agarra, ademas se queda pegada
    for k, m in enumerate(manos):
        j = e.id[m.hueso]
        if cerrar:
            firmes.append(_pegar(m, j, datos, k, ts, D[:, k], Q[:, k]))
        gira = np.array([m.encarar(d[4][k], C.exp_rot(Q[i, k][None])[0] @ d[2][j], d[3][j] + D[i, k], rodar=2.0 if cerrar else .6) for i, d in enumerate(datos)])
        Q[:, k] = C.log_rot(C.exp_rot(_liso(gira, ts, 3.0)) @ C.exp_rot(Q[:, k]))
    base = D.copy()
    giro = lambda i, k, R: C.exp_rot(Q[i, k][None])[0] @ R
    for vuelta, sigma in ((0, 2.0), (1, 1.2), (2, 0)):
        for i, (t0, B0, R, H, cs, gs, Dr) in enumerate(datos):
            for k, m in enumerate(manos):
                j = e.id[m.hueso]
                if cerrar and vuelta < 2:               # agarrando: si quedo cerca, llega a apoyarse
                    D[i, k] += m.acercar(cs[k], giro(i, k, R[j]), H[j] + D[i, k])
                D[i, k] += m.sacar(cs[k], giro(i, k, R[j]), H[j] + D[i, k])
        if sigma:
            D = base + _liso(D - base, ts, sigma)
    F = np.array([1.0 if pesos is None else pesos.get(t, 1.0) for t in ts])
    D, Q = D * F[:, None, None], Q * F[:, None, None]
    nuevos = []
    for i, (t0, B0, R, H, cs, gs, Dr) in enumerate(datos):
        sol = None
        if max(np.abs(D[i]).max(), np.abs(Q[i]).max() * .1) > 5e-4:
            sol = C.Solucion(e, t0, B0)
            sol.mirada = 0.0
            o = C.Objetivo()
            for x in MIEMBROS + TRONCO:
                if x not in [m.hueso for m in manos]:
                    quieto(o, x, e.id[x], R, H)
            for k, m in enumerate(manos):
                j = e.id[m.hueso]
                o.punto(j, (0, 0, 0), H[j] + D[i, k], C.PESO_FIJO).giro(j, giro(i, k, R[j]), 60.0)
            for _ in range(3):
                if sol.resolver(o, 10, tol=5e-4):
                    break
        Rn, Hn = (sol.R, sol.H) if sol else (R, H)
        dd = []
        for k, m in enumerate(manos):
            j = e.id[m.hueso]
            if cerrar:
                s, _n = cs[k].mide(m.palma @ Rn[j].T + Hn[j])
                cerca = 1 - _s((float(s.min()) - .015) / .045)
                dd.append((cerca, m.agarrar(cs[k], Rn[j], Hn[j]) if cerca > .01 else None))
            else:
                g, _t = m.dedos_a_la_piel(cs[k], Rn[j], Hn[j], gs[k], 0.0)
                dd.append({n: C.log_rot((gs[k][n].T @ g[n])[None])[0] for n in g})
        nuevos.append((sol, dd))
        if avisar:
            avisar()
    # los dedos, suaves en el tiempo
    for k, m in enumerate(manos):
        if cerrar:
            toca = _liso(np.array([x[1][k][0] for x in nuevos]), ts, .9)
            hay = [i for i, x in enumerate(nuevos) if x[1][k][1] is not None]
            abre, lejos = _apertura(ts, toca), m.abierta()
            cierre = {}
            if hay:                                     # mientras agarra, los dedos no vibran
                W = np.exp(-(np.asarray(ts, float)[:, None] - np.asarray(ts, float)[hay][None]) ** 2 / (2 * 2.2 ** 2)) * (toca[hay][None] + 1e-6) + 1e-30
                W /= W.sum(1, keepdims=True)
                cierre = {n: _prom_giros(np.array([nuevos[i][1][k][1][n] for i in hay]), W) for d in m.dedos for n in d}
            for i, x in enumerate(nuevos):
                G0 = datos[i][5][k]
                G = _entre(_entre(G0, lejos, abre[i]), {n: v[i] for n, v in cierre.items()}, toca[i])
                x[1][k] = {n: C.log_rot((G0[n].T @ G[n])[None])[0] for n in G0}
        else:
            for d in m.dedos:
                for n in d:
                    X = _liso(np.array([x[1][k][n] for x in nuevos]), ts, 1.2)
                    for i in range(len(ts)):
                        nuevos[i][1][k][n] = X[i]
        # y una ultima pasada que solo abre: lo que el promedio haya vuelto a meter, sale
        j = e.id[m.hueso]
        for i, (sol, dd) in enumerate(nuevos):
            R, H = (sol.R, sol.H) if sol else (datos[i][2], datos[i][3])
            G = {n: datos[i][5][k][n] @ C.exp_rot(v[None])[0] for n, v in dd[k].items()}
            g, _t = m.dedos_a_la_piel(datos[i][4][k], R[j], H[j], G, 0.0)
            for n in g:
                dd[k][n] = C.log_rot((datos[i][5][k][n].T @ g[n])[None])[0] * F[i]
    for i, t in enumerate(ts):
        sol, dd = nuevos[i]
        algo = sol is not None or any(np.abs(v).max() > 2e-3 for x in dd for v in x.values())
        if not algo or F[i] < 1e-3:
            continue
        cambio += 1
        reparto.poner(arm, reparto.valores(arm, cv, huesos, t))
        if sol is not None:
            loc, propios = puente.desarmar(e, sol.t, sol.B, datos[i][6])
            qs = C.mat_quat(propios)
            for j, n in enumerate(e.nombres):
                if np.abs(sol.B[j] - sol.B0[j]).max() > 1e-6:
                    puente.poner_giro(arm.pose.bones[n], Quaternion(qs[j]))
                    puente.clave_giro(arm.pose.bones[n], t)
            if np.abs(sol.t - sol.t0).max() > 1e-6:
                pv = arm.pose.bones["pelvis"]
                pv.location = loc
                pv.keyframe_insert("location", frame=t, group="pelvis")
        for k, m in enumerate(manos):
            for n, v in dd[k].items():
                if np.abs(v).max() > 1e-4:
                    G = datos[i][5][k][n] @ C.exp_rot(v[None])[0]
                    puente.poner_giro(arm.pose.bones[n], Quaternion(C.mat_quat(G[None])[0]))
                    puente.clave_giro(arm.pose.bones[n], t)
    reparto.poner(arm, ahora)
    return cambio


def cuadros_del_tramo(arm, lados, ini, fin):
    """Todos los cuadros entre la primera y la ultima clave del tramo: entre dos claves tambien se puede atravesar."""
    c = cuadros_con_clave(arm, lados, ini, fin)
    return list(range(c[0], c[-1] + 1)) if c else []


def pesos_del_tramo(arm, lados, ts, n=5):
    """El arreglo entra y sale de a poco en los bordes del tramo, salvo donde empieza o termina la animacion."""
    c = cuadros_con_clave(arm, lados, -10 ** 6, 10 ** 6)
    antes, despues = c[0] < ts[0], c[-1] > ts[-1]
    return {t: _s(min((t - ts[0] + 1) / n if antes else 1, (ts[-1] - t + 1) / n if despues else 1)) for t in ts}


def cuadros_con_clave(arm, lados, ini, fin):
    hs = [h + "_" + l for l in lados for h in ("upperarm", "lowerarm", "hand")] + ["pelvis", "spine_05"]
    r = set()
    for h, c in reparto.curvas(arm, hs).items():
        for ejes in c.values():
            for f in ejes.values():
                r.update(round(k.co.x) for k in f.keyframe_points if ini <= k.co.x <= fin)
    return sorted(r)


# ---------------------------------------------------------------- en vivo, con el mouse
CERRAR = {"RESBALA": 0.0, "AGARRA": .7}


class Contacto:
    """La mano que se jala contra el cuerpo del otro. modo: RESBALA, AGARRA o PASA (atraviesa, pero avisa)."""

    def __init__(self, arm, otro, a, modo):
        self.modo, self.a, self.otro = modo, a, otro.name
        self.m = m = Mano(arm, a.hueso[-1])
        R = piel_de(otro)
        self.campo = Campo(arm, otro, choque._pose_ahora(otro, R))
        self.G0 = m.leer(arm)
        self.G = self.G0
        self.antes = {n: (tuple(p.rotation_quaternion), tuple(p.rotation_euler), tuple(p.rotation_axis_angle)) for n, p in ((n, arm.pose.bones[n]) for n in self.G0)}
        self.w = a.s.H0[a.j].copy()
        self.R = a.s.R0[a.j].copy()
        # si ya empieza adentro, sale de a poco a medida que la mueves: nunca salta al agarrar
        s, _n = self._cerca(self.w).mide(m.palma @ self.R.T + self.w)
        self.permiso = max(0.0, AIRE - float(s.min()))
        self.permiso_d = max(self.permiso, .25)
        self.estado, self.puntas, self.destino, self.corrio, self.quieto = "", [], None, 0.0, True
        self.vuelta, self.lejos = np.zeros(3), m.abierta()
        m.aligerar()

    def _cerca(self, w):
        return self.campo.cerca(w, self.m.radio + .04)

    def mover(self, destino):
        """Mueve el arrastre hacia destino, pero sin meter la mano en el otro."""
        a, m = self.a, self.m
        destino = np.asarray(destino, float)
        raton = float(np.linalg.norm(destino - self.destino)) if self.destino is not None else 0.0
        self.destino = destino
        if self.modo == "PASA" or a.girar:
            return a.mover(destino=destino)
        R = self.R
        d = self.destino - R @ a.local - self.w
        largo = float(np.linalg.norm(d))
        tope = .035 + 1.6 * raton                       # resbala rapido, pero sin saltar al otro lado
        if largo > tope:
            d, largo = d * (tope / largo), tope
        self.permiso = max(0.0, self.permiso - .6 * largo)
        self.permiso_d = max(0.0, self.permiso_d - 1.2 * largo)
        c = self.campo.cerca(self.w + d / 2, m.radio_palma + .03 + largo / 2)
        antes = self.w
        pasos = int(min(6, max(1, math.ceil(largo / .03))))
        for _ in range(pasos):
            self.w = self.w + d / pasos
            if len(c.V) >= 8:
                self.w = self.w + m.sacar(c, R, self.w, self.permiso, tope=.08, espalda=.5 if self.permiso > .004 else 0.0, vueltas=4)
        self.corrio = float(np.linalg.norm(self.w - antes))
        giro = None
        if len(c.V) >= 8:                               # la palma se pone plana contra la piel
            R0 = a.s.R0[a.j]                            # siempre desde como estaba al empezar: asi se queda quieta
            v = m.encarar(c, R0, self.w, rodar=2.0 if self.modo == "AGARRA" else .6)
            self.vuelta = self.vuelta + (v - self.vuelta) * .35
            if np.linalg.norm(self.vuelta) > .02:
                giro = C.exp_rot(self.vuelta[None])[0] @ R0
        else:
            self.vuelta = self.vuelta * .6
        a.giro_mano = giro
        return a.mover(destino=self.w + R @ a.local)

    def seguir(self):
        """Mientras el mouse esta quieto: termina de acomodarse."""
        if self.modo == "PASA" or self.a.girar or self.destino is None:
            return self.a.seguir()
        return self.mover(self.destino)

    def terminar(self, arm):
        """Al soltar: que quede asentada del todo."""
        for _ in range(12):
            self.seguir()
            self.a.terminar()
            self.mostrar(arm, True)
            if self.quieto:
                break

    def mostrar(self, arm, ya=False):
        """Acomoda los dedos a la pose que se esta mostrando y mira que esta pasando. ya: sin ir de a poco."""
        a, m = self.a, self.m
        Rs, H = a.e.fk(a.t, a.B)
        giro = np.abs(Rs[a.j] - self.R).max()
        self.R, w = Rs[a.j], H[a.j]
        c = self._cerca(w)
        s, _n = c.mide(m.palma @ self.R.T + w)
        if self.modo == "PASA":
            self.puntas, self.quieto = [], True
            self.estado = "ADENTRO" if s.min() < -.01 else ""
            return
        if self.modo == "AGARRA":                       # lejos queda como estaba, al acercarse se abre y al llegar cierra
            g = float(s.min())
            toca = 1 - _s((g - .015) / .045)
            G = _entre(self.G0, self.lejos, _s((.15 - g) / .07))
            if toca > .01:
                G = _entre(G, m.agarrar(c, self.R, w), toca)
            if toca > .97:                              # ya esta cerrada sobre la piel: alcanza con levantar lo que haya quedado adentro
                raiz = m._raices(self.R, w, G)
                for d in m.dedos:
                    if not d[0].startswith("thumb"):
                        m._levantar(c, d, raiz[d[0]], m._ejes_dedo(d, self.R, raiz[d[0]][0])[1], G, self.permiso_d)
                self.puntas = m.tocan(c, self.R, w, G)
            elif g > .16:
                self.puntas = []
            else:
                G, self.puntas = m.dedos_a_la_piel(c, self.R, w, G, 0.0, self.permiso_d)
        else:
            G, self.puntas = m.dedos_a_la_piel(c, self.R, w, self.G0, 0.0, self.permiso_d)
        falta = 0.0
        for n, g in G.items():
            if not ya:                                  # los dedos van de a poco: no saltan de una forma a otra
                v = C.log_rot((self.G[n].T @ g)[None])[0]
                x = float(np.linalg.norm(v))
                if x > .22:
                    g, falta = self.G[n] @ C.exp_rot((v * (.22 / x))[None])[0], max(falta, x)
            if np.abs(g - self.G[n]).max() > 1e-7:
                puente.poner_giro(arm.pose.bones[n], Quaternion(C.mat_quat(g[None])[0]))
            G[n] = g
        self.G = G
        self.quieto = falta == 0.0 and self.corrio < .0015 and giro < .006
        toca = s.min() < .015 or len(self.puntas) >= 2
        self.estado = ("AGARRA" if self.modo == "AGARRA" else "RESBALA") if toca else ""

    def cancelar(self, arm):
        for n, (q, eu, aa) in self.antes.items():
            p = arm.pose.bones[n]
            p.rotation_quaternion, p.rotation_euler, p.rotation_axis_angle = q, eu, aa

    def clavar(self, arm, cuadro):
        for n in self.G0:
            puente.clave_giro(arm.pose.bones[n], cuadro)

    def vecinos(self, arm, otro, cuadro, n):
        """Los cuadros de al lado tambien se acomodan, cada vez menos al alejarse."""
        if self.modo == "PASA" or n < 1 or not self.estado:
            return
        ts = [t for t in cuadros_con_clave(arm, [self.m.lado], cuadro - n, cuadro + n)]
        if len(ts) > 1:
            arreglar(arm, otro, ts, [self.m.lado], CERRAR[self.modo], pesos={t: 0.0 if t == cuadro else reparto.peso(t - cuadro, n) for t in ts})
