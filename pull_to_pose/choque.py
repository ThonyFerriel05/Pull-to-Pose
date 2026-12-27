"""Choque: lo que jalas empuja a otro personaje, y ese otro recibe sus propias claves.

El rival puede tener cualquier esqueleto. Su piel se mide de la malla, hueso por hueso.
Cada cuadro guarda un "empuje" (cuanto se corre la cadera y cuanto gira cada hueso) que se
suma a la animacion que el rival ya tenia. El empuje queda anotado en su accion, asi se
puede volver a calcular o quitar sin perder la animacion original.
"""
import json
import math
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree
from . import cuerpo as C, puente, reparto

NOTA = "pull_to_pose_choque"
CERCA = .15             # metros: desde aca se vigila el contacto, aunque todavia no toque
MOVIO = .003            # metros: por debajo de esto una parte cuenta como quieta
BLANDO = .02            # el contacto cede un poco: si dos partes lo aprietan de lados opuestos no sale disparado
MARGEN = 60             # cuadros a cada lado que se revisan como mucho
# cuanto cede cada parte (metros o radianes); a mas valor, mas se mueve esa parte
CEDE = (("spine", .12), ("neck", .30), ("head", .30), ("clavicle", .15), ("upperarm", .50), ("lowerarm", .15), ("hand", .30),
        ("thigh", .40), ("calf", .20), ("foot", .20), ("pelvis", .12), ("jaw", .05))
MEMORIA = {}


# ---------------------------------------------------------------- esferas del que pega
def esferas(e):
    """Partes que pueden golpear: manos, antebrazos, pies, canillas, rodillas y cabeza."""
    j, o, r = [], [], []
    def pon(h, us, radio):
        for u in us:
            j.append(e.id[h]); o.append((0, u * e.largo[e.id[h]], 0)); r.append(radio * e.talla)
    for s in C.LADOS:
        pon("hand_" + s, (.45, 1.1), .045)
        pon("lowerarm_" + s, (.15, .45, .75), .045)
        pon("foot_" + s, (0, .5, 1, 1.35), .045)
        pon("calf_" + s, (0, .35, .7), .055)
    pon("head", (.5,), .11)
    return np.array(j), np.array(o, float), np.array(r)


RODILLAS = (9, 21)      # donde pone esferas() las dos rodillas; la cabeza es la ultima


def hacia_el(P, G, partes):
    """Direccion del que pega al rival: de la linea cabeza-rodillas de uno al centro del otro."""
    a, b = P[-1], (P[RODILLAS[0]] + P[RODILLAS[1]]) / 2
    c = G[partes, :3, 3].mean(0)
    ab = b - a
    d = c - a - min(1.0, max(0.0, (c - a) @ ab / max(ab @ ab, 1e-9))) * ab
    return d / (np.linalg.norm(d) + 1e-9)


class Lados:
    """Por donde entro cada esfera: 0 afuera, 1 empuja, 2 pasa sin empujar (vino por atras, como en un abrazo).
    De las que empujan se recuerda la cara por la que entraron, asi no se confunde aunque entren hondo."""

    def __init__(self, n):
        self.modo, self.parte = np.zeros(n, int), np.zeros(n, int)
        self.pt, self.n = np.zeros((n, 3)), np.zeros((n, 3))

    def copia(self):
        r = Lados(len(self.modo))
        r.modo, r.parte, r.pt, r.n = self.modo.copy(), self.parte.copy(), self.pt.copy(), self.n.copy()
        return r

    def a_lista(self):
        return [[int(i), int(self.modo[i]), int(self.parte[i])] + np.round(np.concatenate([self.pt[i], self.n[i]]), 4).tolist() for i in np.flatnonzero(self.modo)]

    @classmethod
    def de_lista(cls, n, lista):
        r = cls(n)
        for f in lista or ():
            i = f[0]
            r.modo[i], r.parte[i], r.pt[i], r.n[i] = f[1], f[2], f[3:6], f[6:9]
        return r


# ---------------------------------------------------------------- el rival
def mallas(arm):
    import bpy
    return [o for o in bpy.data.objects if o.type == "MESH" and (o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers))]


class Rival:
    CELDA = .047            # separacion entre los puntos de la piel, para un cuerpo de 1,6 m
    MUESTRAS = 6000

    def __init__(self, arm):
        bs = arm.data.bones
        self.nombres = [b.name for b in bs]
        self.id = {n: i for i, n in enumerate(self.nombres)}
        n = self.n = len(bs)
        self.padre = np.array([self.id[b.parent.name] if b.parent else -1 for b in bs])
        rest = np.array([b.matrix_local for b in bs])
        self.rel = rest.copy()
        prof = np.zeros(n, int)
        for i in range(n):                              # los padres vienen antes que los hijos
            if self.padre[i] >= 0:
                self.rel[i] = np.linalg.inv(rest[self.padre[i]]) @ rest[i]
                prof[i] = prof[self.padre[i]] + 1
        self.niveles = [np.flatnonzero(prof == k) for k in range(prof.max() + 1)]
        self.cadera = self.id["pelvis"] if "pelvis" in self.id else int(np.flatnonzero(self.padre < 0)[0])
        anc = np.zeros((n, n), bool)
        for i in range(n):
            k = i
            while k >= 0:
                anc[i, k] = True
                k = self.padre[k]
        self.anc = anc & anc[:, self.cadera][None, :]   # solo giran la cadera y lo que cuelga de ella
        self._piel(arm, rest)
        self.talla = max(float(np.ptp(rest[:, 2, 3])), .1) / 1.6
        cede = np.full(n, .10)
        for i, b in enumerate(self.nombres):
            cede[i] = next((v for k, v in CEDE if b.lower().startswith(k)), .10)
        self.cede2 = np.concatenate([np.full(3, .10 * self.talla), np.repeat(cede, 3)]) ** 2

    def _piel(self, arm, rest):
        """Puntos repartidos sobre la malla, con su normal y sus huesos. Solo lo de afuera y con cuerpo (no alas ni garras)."""
        azar = np.random.default_rng(1)
        V, N, W, Bw, Gr = [], [], [], [], []
        alto = max(float(np.ptp(rest[:, 2, 3])), .1)
        for o in mallas(arm):
            me = o.data
            if not me.polygons:
                continue
            M = np.array(arm.matrix_world.inverted() @ o.matrix_world)
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            me.calc_loop_triangles()
            tri = np.empty(len(me.loop_triangles) * 3, int)
            me.loop_triangles.foreach_get("vertices", tri)
            tri = tri.reshape(-1, 3)
            a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
            n = np.cross(b - a, c - a)
            area = np.linalg.norm(n, axis=1)
            n /= area[:, None] + 1e-15
            if np.linalg.det(M[:3, :3]) < 0:
                n = -n
            k = azar.choice(len(tri), self.MUESTRAS, p=area / area.sum())
            u = np.sqrt(azar.random(self.MUESTRAS))
            v = azar.random(self.MUESTRAS)
            bar = np.stack([1 - u, u * (1 - v), u * v], 1)
            pt = np.einsum("ni,nij->nj", bar, np.stack([a[k], b[k], c[k]], 1))
            nn = n[k]
            grupos = {g.index: self.id[g.name] for g in o.vertex_groups if g.name in self.id}
            peso = np.zeros((len(co), self.n), np.float32)
            for x in me.vertices:
                for g in x.groups:
                    if g.group in grupos:
                        peso[x.index, grupos[g.group]] += g.weight
            pw = np.einsum("ni,nij->nj", bar, peso[tri[k]])
            arbol = BVHTree.FromPolygons(co.tolist(), tri.tolist())
            # uno por celda, asi quedan parejos
            _, uno = np.unique(np.floor(pt / (self.CELDA * alto / 1.6)).astype(int), axis=0, return_index=True)
            for q in uno:
                if pw[q].sum() < .3:
                    continue
                P, D = Vector(pt[q]), Vector(nn[q])
                h = arbol.ray_cast(P - D * 1e-4 * alto, -D)
                if h[0] is None or h[3] < .035 * alto:
                    continue                            # lamina fina
                x = D.orthogonal().normalized()
                y = D.cross(x)
                if not any(arbol.ray_cast(P + D * 2e-3, d)[0] is None for d in (D, D + x * .8, D - x * .8, D + y * .8, D - y * .8)):
                    continue                            # quedo adentro de otra parte
                m = np.argsort(-pw[q])[:4]
                w = pw[q][m]
                V.append(pt[q]); N.append(nn[q]); W.append(w / w.sum()); Bw.append(m); Gr.append(h[3])
        self.hay = len(V) > 20
        if not self.hay:
            return
        self.V, self.N, self.W, self.Bw, self.grueso = np.array(V), np.array(N), np.array(W, float), np.array(Bw), np.array(Gr)
        o = np.argsort(self.Bw[:, 0], kind="stable")    # juntos los de cada hueso; sin dedos ni partes muy chicas
        o = o[np.bincount(self.Bw[:, 0], minlength=self.n)[self.Bw[o, 0]] >= 9]
        self.V, self.N, self.W, self.Bw, self.grueso = self.V[o], self.N[o], self.W[o], self.Bw[o], self.grueso[o]
        self.partes, self.desde, self.cual = np.unique(self.Bw[:, 0], return_index=True, return_inverse=True)
        self.V1 = np.concatenate([self.V, np.ones((len(self.V), 1))], 1)[..., None]
        self.medio = np.array([self.V[self.cual == k].mean(0) for k in range(len(self.partes))])
        self.bulto = np.array([np.linalg.norm(self.V[self.cual == k] - self.medio[k], axis=1).max() for k in range(len(self.partes))])
        self.inv = np.linalg.inv(rest)
        self.suave = 2 * (.034 * alto / 1.6) ** 2

    def piel(self, G, q=None):
        """Puntos y normales en la pose G. q: cuales partes (todas si es None)."""
        V, N, W, Bw = (self.V1, self.N, self.W, self.Bw) if q is None else (self.V1[q], self.N[q], self.W[q], self.Bw[q])
        T = (G @ self.inv)[:, :3]
        A = (W[:, None] @ T.reshape(self.n, 12)[Bw])[:, 0].reshape(-1, 3, 4)
        return (A @ V)[..., 0], (T[Bw[:, 0], :, :3] @ N[..., None])[..., 0]

    def pose(self, base, X):
        """base: (giros n,3,3; lugares n,3). X[0]: corrimiento de la cadera; X[1:]: giro extra de cada hueso."""
        R0, L = base
        B = np.zeros((self.n, 4, 4))
        B[:, :3, :3] = R0 @ C.exp_rot(X[1:])
        B[:, :3, 3], B[:, 3, 3] = L, 1
        A = self.rel @ B
        G = np.empty_like(A)
        for k, js in enumerate(self.niveles):
            G[js] = A[js] if k == 0 else G[self.padre[js]] @ A[js]
            if self.cadera in js:
                G[self.cadera, :3, 3] += X[0]
        return G

    def contactos(self, G, P, r, margen=CERCA):
        """Todos los roces: (esfera, hueso, hondura, direccion de salida). Uno por cada parte del rival que este cerca."""
        # primero se descartan las partes enteras que quedan lejos
        T = (G @ self.inv)[self.partes]
        c = np.einsum("kij,kj->ki", T[:, :3, :3], self.medio) + T[:, :3, 3]
        ok = ((np.linalg.norm(P[:, None] - c[None], axis=2) - r[:, None]).min(0) if len(P) else np.full(len(c), 9.0)) < self.bulto * 1.15 + margen
        if not ok.any():
            z = np.zeros(0, int)
            return z, z, np.zeros(0), np.zeros((0, 3))
        q = np.flatnonzero(ok[self.cual])
        partes, desde, cual = self.partes[ok], np.concatenate([[0], np.cumsum(np.bincount(self.cual, minlength=len(ok))[ok])[:-1]]), (np.cumsum(ok) - 1)[self.cual[q]]
        V, N = self.piel(G, q)
        P = P - V[0]
        V = V - V[0]
        d2 = np.maximum((P * P).sum(1)[:, None] + (V * V).sum(1)[None] - 2 * P @ V.T, 0)
        m = np.minimum.reduceat(d2, desde, axis=1)
        s, k = np.nonzero(m < (r[:, None] + margen) ** 2)
        if len(s) == 0:
            return s, s, np.zeros(0), np.zeros((0, 3))
        w = np.exp(-np.minimum((d2[s] - m[s, k][:, None]) / self.suave, 40)) * (cual[None] == k[:, None])
        w /= w.sum(1, keepdims=True)
        n = w @ N
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        plano = ((P[s] - w @ V) * n).sum(1)             # distancia a la superficie, con signo
        lejos = np.sqrt(m[s, k])
        # adentro solo si no paso de largo: mas hondo que el grosor de esa parte es que esta del otro lado
        dentro = (plano < 0) & (-plano > .6 * lejos) & (-plano < .7 * (w @ self.grueso[q]))
        k0 = (np.where(cual[None] == k[:, None], d2[s], 9e9)).argmin(1)
        n = np.where((dentro | (plano > .6 * lejos))[:, None], n, (P[s] - V[k0]) / (lejos[:, None] + 1e-9))
        dist = np.where(dentro, plano, np.maximum(plano, lejos - .02))
        return s, partes[k], r[s] - dist, n

    def hondo(self, G, P, r):
        """Cuanto entra cada esfera."""
        s, _, h, _ = self.contactos(G, P, r)
        x = np.full(len(P), -CERCA)
        np.maximum.at(x, s, h)
        return x

    def mirar(self, lados, G, piel, P0, P1, r, permitido, usa):
        """Actualiza por donde entra cada esfera al ir de P0 a P1, contra el rival en su lugar (pose G, con su piel ya puesta)."""
        us = np.flatnonzero(usa)
        if len(us) == 0:
            return
        V, N = piel
        d = np.linalg.norm(P1[us] - P0[us], axis=1).max()
        pasos = int(min(12, max(1, math.ceil(d / .03))))
        va = hacia_el(P0, G, self.partes)
        T = (G @ self.inv)[:, :3]
        for k in range(1, pasos + 1):
            P = P0[us] + (P1[us] - P0[us]) * k / pasos
            d2 = (P * P).sum(1)[:, None] + (V * V).sum(1)[None] - 2 * P @ V.T
            q = np.argpartition(d2, 5, axis=1)[:, :5]
            c = np.maximum(np.take_along_axis(d2, q, 1), 0)
            w = np.exp(-(c - c.min(1, keepdims=True)) / self.suave)
            w /= w.sum(1, keepdims=True)
            n = np.einsum("sk,ski->si", w, N[q])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            pt = np.einsum("sk,ski->si", w, V[q])
            plano = ((P - pt) * n).sum(1)
            dist = np.where(plano < 0, plano, np.maximum(plano, np.sqrt(c.min(1)) - .02))
            h = r[us] - dist
            adentro = h > permitido[us] + .002
            entra = adentro & (lados.modo[us] == 0)
            lados.modo[us[~adentro]] = 0
            if entra.any():
                e, x = us[entra], np.flatnonzero(entra)
                b = self.Bw[q[x, c[x].argmin(1)], 0]
                lados.modo[e] = np.where(-n[x] @ va > -.35, 1, 2)
                lados.parte[e] = b
                lados.n[e] = np.einsum("nji,nj->ni", T[b][:, :, :3], n[x])
                lados.pt[e] = np.einsum("nji,nj->ni", T[b][:, :, :3], P[x] - n[x] * dist[x][:, None] - T[b][:, :, 3])

    def frenar(self, base, X0, X1, tope):
        """De X0 a X1 sin que ningun hueso se corra mas que tope. Devuelve tambien si llego."""
        d = np.linalg.norm(self.pose(base, X1)[:, :3, 3] - self.pose(base, X0)[:, :3, 3], axis=1).max()
        return (X1, True) if d <= tope else (X0 + (X1 - X0) * (tope / d), False)

    def resolver(self, base, P, r, permitido, X, centro, lados, usa, vueltas=6):
        """El empuje mas chico (contado desde centro) que deja a las esferas afuera."""
        us = np.flatnonzero(usa & (lados.modo != 2))
        if not (lados.modo[us] == 1).any():
            return centro.copy(), False                 # nada lo empuja
        va = hacia_el(P, self.pose(base, centro), self.partes)
        P, r, permitido, toca = P[us], r[us], permitido[us], False
        modo, parte = lados.modo[us], lados.parte[us]
        for v in range(vueltas):
            G = self.pose(base, X)
            s, b, h, n = self.contactos(G, P, r)
            T = (G @ self.inv)[parte, :3]
            cara = np.einsum("nij,nj->ni", T[:, :, :3], lados.n[us])
            sale = r - ((P - np.einsum("nij,nj->ni", T[:, :, :3], lados.pt[us]) - T[:, :, 3]) * cara).sum(1)
            bien = np.where(modo[s] == 1, (n * cara[s]).sum(1) > .25, -n @ va > -.35) if len(s) else np.zeros(0, bool)
            if v == 0 and len(s):                       # mientras resbala por la piel, la cara por la que empuja va cambiando
                for i in np.flatnonzero(bien & (modo[s] == 1) & (b == parte[s]) & (np.abs(h) < .03)):
                    k = us[s[i]]
                    if -n[i] @ va < -.6:
                        lados.modo[k] = 2               # dio la vuelta hasta la espalda
                    lados.n[k] = T[s[i], :, :3].T @ n[i]
                    lados.pt[k] = T[s[i], :, :3].T @ (P[s[i]] - n[i] * (r[s[i]] - h[i]) - T[s[i], :, 3])
            # las que entraron hondo se miden contra la cara por la que entraron
            tiene = np.zeros(len(us), bool)
            tiene[s[bien & (b == parte[s])]] = True
            m = np.flatnonzero((modo == 1) & ~tiene)
            hondo = m[sale[m] > .25 * self.talla]       # ya lo atraveso: se suelta en vez de tirarlo lejos
            lados.modo[us[hondo]] = 2
            m = m[sale[m] <= .25 * self.talla]
            s, b, h, n = np.concatenate([s[bien], m]), np.concatenate([b[bien], parte[m]]), np.concatenate([h[bien], sale[m]]), np.concatenate([n[bien], cara[m]])
            c = h - permitido[s]
            if len(s) == 0:
                nuevo = centro.copy()
            else:
                J = np.zeros((len(s), self.n + 1, 3))
                J[:, 0] = -n
                d = P[s][:, None] - G[None, :, :3, 3]
                m = np.cross(d, -n[:, None])
                J[:, 1:] = np.einsum("nji,snj->sni", G[:, :3, :3], m) * self.anc[b][..., None]
                J = J.reshape(len(s), -1)
                c = c + J @ (X - centro).ravel()
                JS = J * self.cede2
                A = JS @ J.T
                A[np.diag_indices_from(A)] *= 1 + BLANDO
                A[np.diag_indices_from(A)] += 1e-7
                mu = np.zeros(len(s))
                if c.max() > 0:
                    dg = np.diagonal(A)
                    for _ in range(60):
                        antes = mu.copy()
                        for i in np.flatnonzero((mu > 0) | (c - A @ mu > 0)):
                            mu[i] = max(0.0, mu[i] + (c[i] - A[i] @ mu) / dg[i])
                        if np.abs(mu - antes).max() <= 1e-4 * mu.max():
                            break
                toca = bool(mu.max() > 0)
                nuevo = centro + (JS.T @ mu).reshape(-1, 3)
            paso = nuevo - X
            k = min(1.0, .12 / (np.linalg.norm(paso[0]) + 1e-9), .5 / (np.abs(paso[1:]).max() + 1e-9))
            X = X + paso * k
            if k == 1.0 and np.abs(paso).max() < 4e-4:
                break
        return X, toca


def rival_de(arm):
    clave = (arm.name, arm.data.name, len(arm.data.bones), tuple((o.name, len(o.data.vertices)) for o in mallas(arm)))
    if clave not in MEMORIA:
        MEMORIA.clear()
        MEMORIA[clave] = Rival(arm)
    return MEMORIA[clave]


# ---------------------------------------------------------------- leer y anotar
def _giro_de(c, modo):
    if modo == "QUATERNION":
        return Quaternion(c["rotation_quaternion"]).normalized()
    if modo == "AXIS_ANGLE":
        a = c["rotation_axis_angle"]
        return Quaternion(a[1:], a[0])
    from mathutils import Euler
    return Euler(c["rotation_euler"], modo).to_quaternion()


def _base(arm, R, v):
    q = np.array([_giro_de(v[n], arm.pose.bones[n].rotation_mode) for n in R.nombres])
    return C.quat_mat(q), np.array([v[n]["location"] for n in R.nombres], float)


def _pose_ahora(arm, R):
    pb = arm.pose.bones
    return C.quat_mat(np.array([puente.quat_de(pb[n]) for n in R.nombres])), np.array([pb[n].location for n in R.nombres], float)


def leer_nota(arm):
    ad = arm.animation_data
    t = ad.action.get(NOTA) if ad and ad.action else None
    d = json.loads(t) if t else {}
    ent = lambda k: {int(f): v for f, v in d.get(k, {}).items()}
    return {"x": ent("x"), "c": ent("c"), "o": ent("o"), "anclas": ent("anclas"), "lados": ent("lados"), "creadas": d.get("creadas", {})}


def _a_dicc(R, X):
    r = {R.nombres[i - 1] if i else "": [round(float(v), 6) for v in X[i]] for i in np.flatnonzero(np.abs(X).max(1) > 2e-5)}
    return r


def _de_dicc(R, d):
    X = np.zeros((R.n + 1, 3))
    for h, v in (d or {}).items():
        if h == "" or h in R.id:
            X[R.id[h] + 1 if h else 0] = v
    return X


def _con_empuje(R, base, X, signo=1):
    """Valores de los canales con el empuje sumado (o restado)."""
    B, L = base
    B2, L2 = B @ C.exp_rot(signo * X[1:]), L.copy()
    if np.abs(X[0]).max() > 0:
        c, p = R.cadera, R.padre[R.cadera]
        M = R.rel[c]
        if p >= 0:
            M = R.pose(base, np.zeros_like(X))[p] @ M
        L2[c] = L[c] + signo * np.linalg.solve(M[:3, :3], X[0])
    return B2, L2


def _poner(arm, R, v, X):
    """Escribe en los huesos movidos."""
    qs = C.mat_quat(v[0])
    for i in np.flatnonzero(np.abs(X[1:]).max(1) > 0):
        puente.poner_giro(arm.pose.bones[R.nombres[i]], Quaternion(qs[i]))
    if np.abs(X[0]).max() > 0:
        arm.pose.bones[R.nombres[R.cadera]].location = v[1][R.cadera]


def _claves(cv, h):
    """Cuadros con clave de un hueso."""
    r = set()
    for ejes in cv.get(h, {}).values():
        for f in ejes.values():
            r.update(round(k.co.x, 3) for k in f.keyframe_points)
    return r


class Choque:
    """Un arrastre contra un rival. Se crea al agarrar, vivo() en cada movimiento, y soltar() al final."""

    def __init__(self, arm, rival, e, cuadro):
        self.arm, self.riv, self.e, self.cuadro = arm.name, rival.name, e, cuadro
        self.R = R = rival_de(rival)
        M = np.array(rival.matrix_world.inverted() @ arm.matrix_world)
        self.M = M
        self.j, self.o, r = esferas(e)
        self.r = r * np.cbrt(abs(np.linalg.det(M[:3, :3])))
        self.nota = leer_nota(rival)
        self.X = _de_dicc(R, self.nota["x"].get(cuadro))
        self.centro = _de_dicc(R, self.nota["c"].get(cuadro))
        ahora = _pose_ahora(rival, R)
        self.base = _con_empuje(R, ahora, self.X, -1)
        self.antes = {n: (tuple(p.rotation_quaternion), tuple(p.rotation_euler), tuple(p.rotation_axis_angle), tuple(p.location)) for n, p in ((n, rival.pose.bones[n]) for n in R.nombres)}
        self.P = self.lugares(*puente.leer(arm, e))
        # lo que ya se tocaba antes de posar no cuenta: solo empuja lo que entra de mas
        self.P0 = np.array(self.nota["o"][cuadro]) if cuadro in self.nota["o"] else self.P
        self.permitido = self.entra(self.base, self.centro, self.P0)
        self.movido = np.abs(self.X).max(1) > 0
        self.lados = Lados(len(self.j))
        self.G0 = R.pose(self.base, self.centro)
        self.piel0 = R.piel(self.G0)
        self.toco, self.quieto = False, True
        self.arranco = False
        self.calma, self.rumbo = 1.0, np.zeros((R.n + 1, 3))
        self.usa = np.zeros(len(self.j), bool)          # solo empujan las partes que moviste
        self._recordar()

    def _recordar(self):
        """Si el rival ya venia empujado en este cuadro, retoma por donde lo empujaba cada parte."""
        self.usa = np.linalg.norm(self.P - self.P0, axis=1) > MOVIO
        g = self.nota["lados"].get(self.cuadro)
        if g is not None:
            self.lados = Lados.de_lista(len(self.j), g)
        else:
            self.R.mirar(self.lados, self.G0, self.piel0, self.P0, self.P, self.r, self.permitido, self.usa)

    def lugares(self, t, B):
        Rg, H = self.e.fk(t, B)
        p = np.einsum("sij,sj->si", Rg[self.j], self.o) + H[self.j]
        return p @ self.M[:3, :3].T + self.M[:3, 3]

    def entra(self, base, X, P):
        return np.maximum(0.0, self.R.hondo(self.R.pose(base, X), P, self.r))

    def vivo(self, rival, a):
        """Lleva el rival adonde lo empuja la pose actual del arrastre. Si le falta para llegar, quieto queda en False."""
        R, P = self.R, self.lugares(a.t, a.B)
        largo = np.linalg.norm(P - self.P, axis=1).max()
        pasos = int(min(4, max(1, math.ceil(largo / .045))))
        self.permitido = np.minimum(self.permitido, self.entra(self.base, self.centro, P))
        self.usa |= np.linalg.norm(P - self.P0, axis=1) > MOVIO
        toca = False
        # nadie sale mas rapido que la mano que lo empuja, ni pega saltos: si falta, llega en los cuadros que siguen
        self.arranco |= largo > 1e-4
        tope = (0 if not self.arranco else .035 if largo < .002 else min(.07, 1.7 * largo + .01)) * R.talla
        if not self.arranco:
            return
        for k in range(1, pasos + 1):
            A, Q = self.P + (P - self.P) * (k - 1) / pasos, self.P + (P - self.P) * k / pasos
            R.mirar(self.lados, self.G0, self.piel0, A, Q, self.r, self.permitido, self.usa)
            X, toca = R.resolver(self.base, Q, self.r, self.permitido, self.X, self.centro, self.lados, self.usa, 4 if k == pasos else 2)
            d = X - self.X
            # si duda entre ir y volver, se mueve cada vez menos: asi no tiembla
            self.calma = max(.12, self.calma * .5) if (d * self.rumbo).sum() < 0 else min(1.0, self.calma * 1.6)
            antes = self.X
            self.X, self.quieto = R.frenar(self.base, antes, X, tope / pasos * self.calma)
            self.rumbo = self.X - antes
        self.P, self.toco = P, toca
        self.X[np.abs(self.X).max(1) < 2e-5] = 0
        self.movido |= np.abs(self.X).max(1) > 0
        if self.movido.any():
            m = np.where(self.movido[:, None], 1.0, 0.0)
            _poner(rival, self.R, _con_empuje(self.R, self.base, self.X), m)

    def cancelar(self, rival):
        for n, (q, eu, aa, l) in self.antes.items():
            p = rival.pose.bones[n]
            p.rotation_quaternion, p.rotation_euler, p.rotation_axis_angle, p.location = q, eu, aa, l

    # ---- la linea de tiempo
    def _tramo(self, arm, vecinos, ini, fin):
        """Cuadros en los que la clave nueva cambia al personaje."""
        cv, c = reparto.curvas(arm, C.CUERPO), self.cuadro
        k = sorted(set().union(*[_claves(cv, h) for h in C.CUERPO]) if cv else set())
        a = [x for x in k if x < c - vecinos - .5]
        b = [x for x in k if x > c + vecinos + .5]
        lo = a[-1] if a else c - vecinos - 1
        hi = b[0] if b else fin
        return int(max(min(ini, c), lo, c - MARGEN)), int(min(max(fin, c), math.ceil(hi), c + MARGEN))

    def _personaje(self, arm, ts):
        hs = list(C.CUERPO) + puente.ancestros(arm)
        cv = reparto.curvas(arm, hs)
        r = {}
        for t in ts:
            v = reparto.valores(arm, cv, hs, t)
            q = np.array([_giro_de(v[n], arm.pose.bones[n].rotation_mode) for n in self.e.nombres])
            r[t] = self.lugares(*puente.armar(self.e, v["pelvis"]["location"], C.quat_mat(q), puente.raiz(arm, v)))
        return r

    def anotar(self, arm, rival, vecinos, escena):
        """ANTES de guardar la clave: donde estaba el personaje en cada cuadro que va a cambiar."""
        ini, fin = escena.frame_start, escena.frame_end
        self.lim = ini, max(fin, self.cuadro)
        lo, hi = self._tramo(arm, vecinos, ini, fin)
        faltan = [t for t in range(lo, hi + 1) if t not in self.nota["o"] and t != self.cuadro]
        if faltan and self._hay_claves(arm):
            for t, P in self._personaje(arm, faltan).items():
                self.nota["o"][t] = np.round(P, 4).tolist()
        self.nota["o"][self.cuadro] = np.round(self.P0, 4).tolist()

    def _hay_claves(self, arm):
        return bool(reparto.curvas(arm, ("pelvis",)))

    def soltar(self, arm, rival, vuelve):
        """DESPUES de guardar la clave del personaje: rehace el empuje del rival en el tiempo. Devuelve cuantas claves puso."""
        R, nota, c = self.R, self.nota, self.cuadro
        habia = bool(nota["x"])
        if not self.toco and not habia:
            self.cancelar(rival)
            return 0
        _poner(rival, R, self.base, np.ones((R.n + 1, 3)))
        limpiar_claves(rival, R, nota)
        nota["lados"][c] = self.lados.a_lista()
        if self.toco:
            nota["anclas"][c] = _a_dicc(R, self.X)
        else:
            nota["anclas"].pop(c, None)
        nada = np.zeros((R.n + 1, 3))
        ts = list(range(min(nota["o"]), self.lim[1] + 1))
        ts = [t for t in ts if t <= max(nota["o"]) + 3 * vuelve + 2]
        P = self._personaje(arm, ts)
        cv = reparto.curvas(rival, R.nombres)
        base = {t: _base(rival, R, reparto.valores(rival, cv, R.nombres, t)) for t in ts}
        O = {t: np.array(nota["o"][t]) if t in nota["o"] else P[t] for t in ts}
        per = {t: self.entra(base[t], nada, O[t]) for t in ts}
        self._caras(ts, P, O, base, per, nada)
        puestos, viejos = {}, nota["c"]
        for a in sorted(nota["anclas"]):                # hacia atras desde cada golpe, hasta donde empieza el contacto
            if a not in P:
                continue
            X = _de_dicc(R, nota["anclas"][a])
            if a != c:                                  # si despues cambiaste ese cuadro, se acomoda
                ce = _de_dicc(R, viejos.get(a))
                u = np.linalg.norm(P[a] - O[a], axis=1) > MOVIO
                X, toca = R.resolver(base[a], P[a], self.r, np.maximum(per[a], self.entra(base[a], ce, O[a])), X, ce, self.L[a], u, 12)
                if not toca:
                    del nota["anclas"][a]
                    continue
            puestos[a] = X
            t = a - 1
            while t in P and t not in puestos:
                X, toca = self._avanza(t, base[t], P[t + 1], P[t], O[t], per[t], X, nada)
                if not toca:
                    break
                puestos[t] = X
                t -= 1
        xs, cs, golpe = {}, {}, None       # hacia adelante, con el impulso y la vuelta
        for i, t in enumerate(ts):
            centro = nada
            if golpe:
                centro = golpe[1] * _impulso(t - golpe[0], vuelve, golpe[2])
                centro[1:] = np.clip(centro[1:], -1.2, 1.2)
                if np.abs(centro).max() > 0:            # lo que toca por irse para atras no vuelve a empujar
                    per[t] = np.maximum(per[t], self.entra(base[t], centro, O[t]))
            ant = xs[ts[i - 1]] if i else nada
            if t in puestos:
                X, toca = puestos[t], True
                centro = self.centro if t == c else _de_dicc(R, viejos.get(t)) if t in nota["anclas"] else nada
            elif np.linalg.norm(P[t] - O[t], axis=1).max() <= MOVIO:
                X, toca = centro.copy(), False          # aca no moviste nada: solo sigue el envion
            else:
                X, toca = self._avanza(t, base[t], P[ts[i - 1]] if i else P[t], P[t], O[t], per[t], ant if toca_antes(golpe, t) else centro, centro)
            if toca:
                v = np.linalg.norm(X[0] - ant[0]) + .3 * np.abs(X[1:] - ant[1:]).max()
                crece = np.abs(X).sum() > np.abs(ant).sum() + 1e-4
                golpe = (t, X.copy(), min(1.0, v / .12) * .5 if crece else 0.0)
            X = np.where(np.abs(X).max(1, keepdims=True) < 2e-5, 0, np.round(X, 6))
            xs[t], cs[t] = X, centro
        self._alisar(ts, base, xs, vuelve)
        vivos = [t for t in ts if np.abs(xs[t]).max() > 0]
        nota["x"] = {t: _a_dicc(R, xs[t]) for t in vivos}
        nota["c"] = {t: _a_dicc(R, cs[t]) for t in vivos if np.abs(cs[t]).max() > 0}
        n = self._escribir(rival, cv, base, xs, vivos, nota)
        guardar_nota(rival, nota)
        fin = base.get(c) or self.base
        todos = np.ones((R.n + 1, 3))
        _poner(rival, R, _con_empuje(R, fin, xs.get(c, nada)), todos)
        return n

    def _alisar(self, ts, base, xs, vuelve):
        """Une los golpes seguidos: entre uno y otro el rival no se cae ni va y viene. Un golpe solo queda igual."""
        R, nada = self.R, np.zeros((self.R.n + 1, 3))
        vivos = [i for i, t in enumerate(ts) if np.abs(xs[t]).max() > 0]
        if len(vivos) < 3:
            return
        a, b = vivos[0], vivos[-1] + 1
        us = ts[a:b]
        X = np.array([xs[t] for t in us])
        quieto = np.array([R.pose(base[t], nada)[:, :3, 3] for t in us])
        lejos = lambda i: R.pose(base[us[i]], X[i])[:, :3, 3] - quieto[i]
        D = np.array([lejos(i) for i in range(len(us))])
        m = np.linalg.norm(D, axis=2).max(1)
        # pozos: menos empuje que antes Y que despues, dentro del tiempo en que todavia no volvio
        w = max(3, int(vuelve))
        tapa = np.array([min(m[max(0, i - w):i + 1].max(), m[i:i + w + 1].max()) for i in range(len(m))])
        pozo = m < tapa - .012 * R.talla
        if pozo.any():
            bien = np.flatnonzero(~pozo)
            for i in np.flatnonzero(pozo):
                j, k = bien[bien < i][-1], bien[bien > i][0]
                X[i] = X[j] + (X[k] - X[j]) * ((i - j) / (k - j))
                D[i] = lejos(i)
        # vaiven: cuadros que van para un lado y al siguiente vuelven
        for _ in range(40):
            d = np.diff(D, axis=0)
            va = np.sqrt(np.maximum(0, -(d[1:] * d[:-1]).sum(2))).max(1)
            mal = np.flatnonzero(va > .008 * R.talla) + 1
            if len(mal) == 0:
                break
            X[mal] = .5 * X[mal] + .25 * (X[mal - 1] + X[mal + 1])
            for i in mal:
                D[i] = lejos(i)
        for i, t in enumerate(us):
            xs[t] = np.where(np.abs(X[i]).max(1, keepdims=True) < 2e-5, 0, np.round(X[i], 6))

    def _caras(self, ts, P, O, base, per, nada):
        """Por donde empuja cada parte en cada cuadro: sale del cuadro que se poso mas cerca y se sigue de cuadro en cuadro."""
        R, n, self.L = self.R, len(self.j), {}
        hechos = [t for t in self.nota["lados"] if t in P] or [self.cuadro]
        for t in hechos:
            self.L[t] = Lados.de_lista(n, self.nota["lados"].get(t))
        piel = {}
        def sigue(a, t):
            u = np.linalg.norm(P[t] - O[t], axis=1) > MOVIO
            L = self.L[a].copia()
            L.modo[~u] = 0
            if u.any():
                G = R.pose(base[t], nada)
                R.mirar(L, G, R.piel(G), P[a], P[t], self.r, per[t], u)
            return L
        for t in sorted((t for t in ts if t not in self.L), key=lambda t: min(abs(t - a) for a in hechos)):
            a = min(hechos, key=lambda a: abs(t - a))
            v = t - 1 if a < t else t + 1
            self.L[t] = sigue(v if v in self.L else a, t)

    def _avanza(self, t, base, P0, P1, O, per, X, centro):
        u, L = np.linalg.norm(P1 - O, axis=1) > MOVIO, self.L[t]
        if not (L.modo[u] == 1).any():
            return centro.copy(), False                 # nada lo empuja: no hace falta calcular
        d = np.linalg.norm(P1 - P0, axis=1).max()
        pasos = int(min(8, max(1, math.ceil(d / .04))))
        toca = False
        for k in range(1, pasos + 1):
            X, toca = self.R.resolver(base, P0 + (P1 - P0) * k / pasos, self.r, per, X, centro, L, u, 6 if k == pasos else 2)
        return X, toca

    def _escribir(self, rival, cv, base, xs, vivos, nota):
        if not vivos:
            return 0
        R = self.R
        movidos = np.flatnonzero(np.max([np.abs(xs[t]).max(1) for t in vivos], 0) > 0)
        # cuadros nuevos: todos mientras cambia rapido, uno de cada dos cuando ya va suave, y los bordes
        nuevos, ult = set(), None
        for t in vivos:
            v = max(np.abs(xs[t] - xs.get(t - 1, 0 * xs[t])).max(), np.abs(xs.get(t + 1, xs[t]) - xs[t]).max())
            if v > .02 or t == self.cuadro or ult is None or t - ult >= 2:
                nuevos.add(t)
                ult = t
        for t in list(vivos):
            for b in (t - 1, t + 1):
                if b in xs and b not in vivos:
                    nuevos.update((b, t))
        n = 0
        creadas = {}
        tiene = {i: _claves(cv, R.nombres[i - 1] if i else R.nombres[R.cadera]) for i in movidos}
        for t in sorted(set(vivos) | nuevos):
            v = _con_empuje(R, base[t], xs[t])
            _poner(rival, R, v, np.isin(np.arange(R.n + 1), movidos)[:, None] * np.ones(3))
            for i in movidos:
                h = R.nombres[i - 1] if i else R.nombres[R.cadera]
                ya = t in tiene[i]
                if not ya and t not in nuevos:
                    continue
                p = rival.pose.bones[h]
                if i:
                    puente.clave_giro(p, t)
                else:
                    p.keyframe_insert("location", frame=t, group=h)
                n += 1
                if not ya:
                    creadas.setdefault("" if not i else h, []).append(t)
        nota["creadas"] = creadas
        return n


def toca_antes(golpe, t):
    return bool(golpe and golpe[0] == t - 1)


def _impulso(d, vuelve, k):
    """Sigue de largo por el envion y despues vuelve a su animacion."""
    a = max(1.0, vuelve * .25)
    if d <= a:
        return 1 + k * math.sin(math.pi / 2 * d / a)
    u = min(1.0, (d - a) / max(vuelve - a, 1))
    return (1 + k) * (.5 + .5 * math.cos(math.pi * u))


def limpiar_claves(rival, R, nota):
    """Deja las claves del rival como estaban antes del empuje."""
    if not nota["x"]:
        return
    hs = {h for d in nota["x"].values() for h in d} | set(nota["creadas"])
    nom = {h: h or R.nombres[R.cadera] for h in hs}
    cv = reparto.curvas(rival, list(R.nombres))
    creadas = {h: set(v) for h, v in nota["creadas"].items()}
    canal = lambda h: "location" if h == "" else {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(rival.pose.bones[h].rotation_mode, "rotation_euler")
    valores, borrar = {}, []
    for h in hs:
        ks = set()
        for f in cv.get(nom[h], {}).get(canal(h), {}).values():
            ks.update(round(k.co.x, 3) for k in f.keyframe_points)
        for t in ks:
            if t in creadas.get(h, ()):
                borrar.append((h, int(t)))
            elif t == int(t) and int(t) in nota["x"]:
                valores.setdefault(int(t), []).append(h)
    guarda = _pose_ahora(rival, R)
    for h in hs:                                        # sin claves propias: vuelve a la pose que tenia
        ks = creadas.get(h, set())
        propias = _claves({0: {canal(h): cv.get(nom[h], {}).get(canal(h), {})}}, 0) - ks
        if ks and not propias:
            t = min(ks)
            v = _con_empuje(R, _base(rival, R, reparto.valores(rival, cv, R.nombres, t)), _de_dicc(R, nota["x"].get(t)), -1)
            if h:
                guarda[0][R.id[h]] = v[0][R.id[h]]
            else:
                guarda[1][R.cadera] = v[1][R.cadera]
    for t, lista in valores.items():
        X = _de_dicc(R, nota["x"][t])
        v = _con_empuje(R, _base(rival, R, reparto.valores(rival, cv, R.nombres, t)), X, -1)
        qs = C.mat_quat(v[0])
        for h in lista:
            p = rival.pose.bones[nom[h]]
            if h:
                q = Quaternion(qs[R.id[h]])
                if p.rotation_mode == "QUATERNION":
                    ejes = cv[h]["rotation_quaternion"]
                    if sum(q[i] * f.evaluate(t) for i, f in ejes.items()) < 0:
                        q.negate()
                    p.rotation_quaternion = q
                else:
                    puente.poner_giro(p, q)
                puente.clave_giro(p, t)
            else:
                p.location = v[1][R.cadera]
                p.keyframe_insert("location", frame=t, group=nom[h])
    for h, t in borrar:
        rival.pose.bones[nom[h]].keyframe_delete(canal(h), frame=t)
    _poner(rival, R, guarda, np.ones((R.n + 1, 3)))


def guardar_nota(rival, nota):
    if not rival.animation_data or not rival.animation_data.action:
        return
    ac = rival.animation_data.action
    if nota["x"]:
        ac[NOTA] = json.dumps(nota, separators=(",", ":"))
    elif NOTA in ac:
        del ac[NOTA]


def quitar(rival):
    """Saca todo el empuje y deja la animacion del rival como era."""
    R, nota = rival_de(rival), leer_nota(rival)
    n = len(nota["x"])
    if n:
        limpiar_claves(rival, R, nota)
        nota["x"] = {}
        guardar_nota(rival, nota)
    return n
