"""Calculo de cuerpo entero (IK). Solo numpy, no depende de Blender.

Todo esta en el espacio del esqueleto, en metros y radianes. Se busca la pose
mas cercana a la de partida que cumple los puntos fijos y el punto que se jala,
con minimos cuadrados amortiguados (Levenberg-Marquardt).
"""
import numpy as np

LADOS = ("l", "r")
CUERPO = (["pelvis"] + ["spine_%02d" % i for i in range(1, 6)] + ["neck_01", "neck_02", "head"]
          + [b + "_" + s for s in LADOS for b in ("clavicle", "upperarm", "lowerarm", "hand")]
          + [b + "_" + s for s in LADOS for b in ("thigh", "calf", "foot")])

# Resistencia de cada articulacion a alejarse de la pose de partida.
RIGIDEZ = {"pelvis": 4.0, "spine": 3.4, "neck": 1.8, "head": 1.8, "clavicle": 1.3, "upperarm": 0.32,
           "lowerarm": 0.25, "hand": 2.0, "thigh": 0.5, "calf": 0.35, "foot": 0.6}
# Masa relativa de cada segmento, para el equilibrio.
MASA = {"pelvis": .14, "spine": .07, "neck": .01, "head": .07, "clavicle": .01, "upperarm": .028,
        "lowerarm": .016, "hand": .008, "thigh": .10, "calf": .045, "foot": .015}
G = np.pi / 180.0
I3 = np.eye(3)


def _tipo(n):
    n = n[:-2] if n[-2:] in ("_l", "_r") else n
    return n.split("_")[0]


def cruz(a, b):
    a0, a1, a2, b0, b1, b2 = a[..., 0], a[..., 1], a[..., 2], b[..., 0], b[..., 1], b[..., 2]
    x = a1 * b2 - a2 * b1
    r = np.empty(x.shape + (3,))
    r[..., 0] = x
    r[..., 1] = a2 * b0 - a0 * b2
    r[..., 2] = a0 * b1 - a1 * b0
    return r


def sesgo(v):
    m = np.zeros(v.shape[:-1] + (3, 3))
    m[..., 0, 1] = -v[..., 2]; m[..., 0, 2] = v[..., 1]
    m[..., 1, 0] = v[..., 2]; m[..., 1, 2] = -v[..., 0]
    m[..., 2, 0] = -v[..., 1]; m[..., 2, 1] = v[..., 0]
    return m


def exp_rot(v):
    # sumar 1e-24 evita dividir por cero sin cambiar nada que se pueda medir
    t2 = (v * v).sum(-1) + 1e-24
    t = np.sqrt(t2)
    a = (np.sin(t) / t)[..., None, None]
    b = np.sin(.5 * t)
    b = (2 * b * b / t2)[..., None, None]
    k = sesgo(v)
    return I3 + a * k + b * (k @ k)


def mat_quat(m):
    """Matriz -> cuaternion (w, x, y, z), estable para cualquier angulo."""
    m = np.asarray(m)
    d0, d1, d2 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    k = np.empty(m.shape[:-2] + (4, 4))
    k[..., 0, 0] = 1 + d0 + d1 + d2
    k[..., 1, 1] = 1 + d0 - d1 - d2
    k[..., 2, 2] = 1 - d0 + d1 - d2
    k[..., 3, 3] = 1 - d0 - d1 + d2
    k[..., 0, 1] = k[..., 1, 0] = m[..., 2, 1] - m[..., 1, 2]
    k[..., 0, 2] = k[..., 2, 0] = m[..., 0, 2] - m[..., 2, 0]
    k[..., 0, 3] = k[..., 3, 0] = m[..., 1, 0] - m[..., 0, 1]
    k[..., 1, 2] = k[..., 2, 1] = m[..., 1, 0] + m[..., 0, 1]
    k[..., 1, 3] = k[..., 3, 1] = m[..., 0, 2] + m[..., 2, 0]
    k[..., 2, 3] = k[..., 3, 2] = m[..., 2, 1] + m[..., 1, 2]
    i = np.argmax(np.diagonal(k, axis1=-2, axis2=-1), -1)
    q = np.take_along_axis(k, i[..., None, None], -2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def quat_mat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def vec3(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def log_rot(m):
    v = np.empty(m.shape[:-1])
    v[..., 0] = m[..., 2, 1] - m[..., 1, 2]
    v[..., 1] = m[..., 0, 2] - m[..., 2, 0]
    v[..., 2] = m[..., 1, 0] - m[..., 0, 1]
    s = np.sqrt((v * v).sum(-1)) * .5
    a = np.arctan2(s, (m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2] - 1) * .5)
    if a.max() < 3.0:
        ch = s < 1e-9
        return v * np.where(ch, .5, a / np.where(ch, 1.0, 2 * s))[..., None]
    return _log_lejos(m)


def _log_lejos(m):
    q = mat_quat(m)
    s = np.linalg.norm(q[..., 1:], axis=-1)
    a = 2 * np.arctan2(s, q[..., 0])
    f = np.where(s < 1e-9, 2.0, a / np.where(s < 1e-9, 1.0, s))
    return q[..., 1:] * f[..., None]


def jr_inv(v):
    """Inversa del jacobiano derecho: como cambia log(R) al girar R en su propio eje."""
    t = np.sqrt((v * v).sum(-1))
    ch = t < 1e-3
    ts = np.where(ch, 1.0, np.minimum(t, 3.1))
    c = np.where(ch, 1 / 12.0, 1 / ts ** 2 - (1 + np.cos(ts)) / (2 * ts * np.sin(ts)))
    k = sesgo(v)
    return I3 + .5 * k + c[..., None, None] * (k @ k)


def arco(a, b):
    """Giro mas corto que lleva la direccion a hasta b."""
    c = float(a @ b)
    k = sesgo(vec3(a, b))
    return I3 + k + k @ k / max(1 + c, 1e-6)


def unit(v):
    return v / np.linalg.norm(v)


class Esqueleto:
    """Datos de reposo. cabezas/colas: {hueso: xyz}; ejes: {hueso: 3x3}; padres: {hueso: hueso}."""

    def __init__(self, cabezas, colas, ejes, padres, escala=None):
        self.nombres = list(CUERPO)
        n = self.n = len(self.nombres)
        self.id = {b: i for i, b in enumerate(self.nombres)}
        self.padre = np.array([-1] + [self.id[padres[b]] for b in self.nombres[1:]])
        self.R0 = np.array([ejes[b] for b in self.nombres], float)
        self.H0 = np.array([cabezas[b] for b in self.nombres], float)
        self.T0 = np.array([colas[b] for b in self.nombres], float)
        self.largo = np.linalg.norm(self.T0 - self.H0, axis=1)
        self.RR = self.R0.copy()
        self.off = np.zeros((n, 3))
        for j in range(1, n):
            p = self.padre[j]
            self.RR[j] = self.R0[p].T @ self.R0[j]
            self.off[j] = self.R0[p].T @ (self.H0[j] - self.H0[p])
        # la talla sirve para que los pesos valgan igual en personajes de otro tamano
        self.talla = escala or (self.H0[self.id["head"], 2] - min(self.T0[:, 2].min(), self.H0[:, 2].min())) / 1.5
        self.anc = np.zeros((n, n), bool)          # anc[b, j]: j es b o antecesor de b
        for b in range(n):
            j = b
            while j >= 0:
                self.anc[b, j] = True
                j = self.padre[j]
        tipos = [_tipo(b) for b in self.nombres]
        self.rig = np.array([RIGIDEZ[t] for t in tipos])
        self.masa = np.array([MASA[t] for t in tipos]); self.masa /= self.masa.sum()
        self.cm_loc = np.stack([np.zeros(n), self.largo * .5, np.zeros(n)], 1)
        self.bis = [self.id[b + "_" + s] for s in LADOS for b in ("calf", "lowerarm")]
        self.libres = np.array([j for j in range(n) if j not in self.bis])
        self.gira = {j: "lowerarm" in self.nombres[j] for j in self.bis}
        self._bisagras()
        self._limites()
        self._grados()

    def _bisagras(self):
        self.eje, self.bis_lim = {}, {}
        for s in LADOS:
            for alto, bajo, sg, mx in (("thigh", "calf", 1, 150), ("upperarm", "lowerarm", -1, 140)):
                a, b = self.id[alto + "_" + s], self.id[bajo + "_" + s]
                da, db = unit(self.H0[b] - self.H0[a]), unit(self.R0[b][:, 1])
                x = self.R0[b][:, 0]
                x = x if x[0] * sg > 0 else -x      # doblar rodilla: pie atras; doblar codo: mano adelante
                c = float(np.arctan2(np.cross(da, db) @ x, da @ db))
                self.eje[b] = self.R0[b].T @ x
                self.bis_lim[b] = (-(c - 2 * G), mx * G - c)

    def _limites(self):
        n = self.n
        lim = np.full((n, 3, 2), 0.0)
        lim[:, :, 0], lim[:, :, 1] = -9.0, 9.0
        def pon(b, x, y, z):
            lim[self.id[b]] = np.array([x, y, z], float) * G
        for i in range(1, 6):
            pon("spine_%02d" % i, (-13, 22), (-14, 14), (-12, 12))
        pon("neck_01", (-22, 25), (-28, 28), (-18, 18)); pon("neck_02", (-22, 25), (-28, 28), (-18, 18))
        pon("head", (-28, 28), (-30, 30), (-18, 18))
        pon("clavicle_l", (-28, 28), (-15, 15), (-10, 35)); pon("clavicle_r", (-28, 28), (-15, 15), (-35, 10))
        for s in LADOS:
            pon("hand_" + s, (-75, 75), (-12, 12), (-28, 28))
            pon("foot_" + s, (-60, 32), (-15, 15), (-25, 25))
        self.lim = lim
        self.lim_j = np.array([j for j in self.libres if lim[j, 0, 1] < 8])
        # hombros y muslos: cono de direcciones y giro sobre si mismos
        self.conos = []
        for s, m in (("l", 1), ("r", -1)):
            for b, c, ang, tw in (("upperarm", (.72 * m, -.66, .05), 112, 95), ("thigh", (.22 * m, -.60, -.76), 100, 55)):
                j = self.id[b + "_" + s]
                Rp = self.R0[self.padre[j]]
                d0 = Rp.T @ self.R0[j][:, 1]
                c = Rp.T @ unit(np.array(c))
                self.conos.append((j, c, arco(d0, c) @ self.RR[j], ang * G, tw * G))

    def _grados(self):
        """Cada grado de libertad: articulacion y columna. 0-2 son la posicion de la cadera."""
        gj, k = [], 3
        self.ini = {}
        for j in range(self.n):
            self.ini[j] = k
            m = 3 if j not in self.bis else (2 if "lowerarm" in self.nombres[j] else 1)
            gj += [j] * m
            k += m
        self.nd = k
        self.gj = np.array(gj)
        self.lib_col = np.array([[self.ini[j] + i for i in range(3)] for j in self.libres])
        prof = self.anc.sum(1)
        self.niveles = [(js, self.padre[js], self.off[js][..., None]) for js in (np.flatnonzero(prof == k) for k in range(2, prof.max() + 1))]
        self.fil_l = np.arange(len(self.libres) * 3).reshape(-1, 3)[:, :, None]
        self.col_l = self.lib_col[:, None, :]
        self.mask = self.anc[:, self.gj].astype(float)      # [hueso, grado]
        self.antes = self.anc[self.gj][:, self.gj].T.astype(float)     # [a, b]: el grado a mueve al b

    def fk(self, t, B):
        n = self.n
        R, H = np.empty((n, 3, 3)), np.empty((n, 3))
        RB = self.RR @ B
        R[0], H[0] = RB[0], t
        for js, ps, of in self.niveles:
            Rp = R[ps]
            R[js] = Rp @ RB[js]
            H[js] = H[ps] + (Rp @ of)[..., 0]
        return R, H


class Objetivo:
    """Lo que se pide: puntos (hueso, punto local, destino, peso) y giros (hueso, giro destino, peso)."""

    def __init__(self):
        self.puntos, self.giros = [], []

    def punto(self, hueso, local, destino, peso=80.0):
        self.puntos.append((hueso, np.asarray(local, float), np.asarray(destino, float), peso)); return self

    def giro(self, hueso, R, peso=20.0):
        self.giros.append((hueso, np.asarray(R, float), peso)); return self


PESO_FIJO, PESO_JALAR = 420.0, 110.0
PESO_FIJO_GIRO, PESO_GIRAR = 120.0, 20.0
HUBER = 0.018


class Solucion:
    """Un arrastre: guarda la pose de partida y va resolviendo desde la ultima pose."""

    def __init__(self, esq, t0, B0):
        self.e = e = esq
        self.t0, self.B0 = np.array(t0, float), np.array(B0, float)
        self.t = self.t0.copy()
        self.B = self.B0.copy()
        self.ang0, self.ang = {}, {}
        q = mat_quat(self.B0)
        for j in e.bis:
            a = 2 * np.arctan2(q[j, 1:] @ e.eje[j], q[j, 0])
            self.ang0[j] = (a + np.pi) % (2 * np.pi) - np.pi
            self.ang[j] = [0.0, 0.0]                         # doblez y giro del antebrazo, desde la partida
        self.anc_t, self.anc_B = self.t0.copy(), self.B0.copy()
        self.anc_ang = {j: 0.0 for j in e.bis}
        self.R0, self.H0 = e.fk(self.t0, self.B0)
        self.R, self.H = self.R0, self.H0
        self.lam = 1e-3
        self.curva = None
        self.sueltos = []                       # articulaciones que siguen a la guia sin entrar en el calculo
        self.act = np.arange(e.nd)              # grados de libertad que si se calculan
        self.inercia = 0.0                      # resistencia a cambiar de golpe entre cuadros
        self.apoyo = None
        # limites ensanchados hasta incluir la pose de partida: asi nunca hay salto al empezar
        v = log_rot(self.B0[e.lim_j])
        self.lo = np.minimum(e.lim[e.lim_j, :, 0], v - 1e-6)
        self.hi = np.maximum(e.lim[e.lim_j, :, 1], v + 1e-6)
        self.blim = {j: (min(e.bis_lim[j][0], self.ang0[j]), max(e.bis_lim[j][1], self.ang0[j])) for j in e.bis}
        self.con = []
        for j, c, Q, am, tm in e.conos:
            a, tw, _, _ = self._cono(j, c, Q, self.R0)
            self.con.append((j, c, Q, max(am, a + 1e-6), max(tm, abs(tw) + 1e-6)))
        self.pesos_rig = e.rig.copy()
        self.rig_giro = {j: .35 for j in e.bis}             # giro del antebrazo sobre si mismo
        self.peso_cadera = 8.0 / e.talla
        self.mirada = 0.9

    def soltar(self, huesos):
        """Estos huesos van con el cuerpo tal como dice la guia: no se calculan, asi que no pueden vibrar."""
        e = self.e
        self.sueltos = [e.id[b] for b in huesos]
        q = np.ones(e.nd, bool)
        q[3:] = ~np.isin(e.gj, self.sueltos)
        self.act = np.flatnonzero(q)
        self.fila_lim = {j: i for i, j in enumerate(e.lim_j)}

    def seguir_guia(self):
        e = self.e
        self.B = self.B.copy()
        for j in self.sueltos:
            if j in self.ang:
                self.ang[j] = [self.anc_ang[j], 0.0]
                self.B[j] = exp_rot(e.eje[j] * self.anc_ang[j]) @ self.B0[j]
            elif j in self.fila_lim:
                i = self.fila_lim[j]
                self.B[j] = exp_rot(np.clip(log_rot(self.anc_B[j][None])[0], self.lo[i], self.hi[i]))
                self.anc_B[j] = self.B[j]
            else:
                self.B[j] = self.anc_B[j]

    # ---- piezas
    def _cono(self, j, c, Q, R):
        e = self.e
        L = R[e.padre[j]].T @ R[j]
        d = L[:, 1]
        cs = max(-1.0, min(1.0, float(c @ d)))
        m = arco(c, d) @ Q
        # giro alrededor de d que separa m de L
        x, y = float(m[:, 0] @ L[:, 0]), float(vec3(m[:, 0], L[:, 0]) @ d)
        return np.arccos(cs), np.arctan2(y, x), d, cs

    def poner_apoyo(self, pies):
        """pies: puntos del piso que sostienen el cuerpo (o None si esta en el aire)."""
        self.apoyo = None
        if pies is None or len(pies) == 0:
            return
        P = np.array(pies, float)[:, :2]
        d, _ = self._fuera(self._centro(self.R0, self.H0)[:2], P)
        self.apoyo = (P, max(.09 * self.e.talla, d + 1e-6))

    @staticmethod
    def _fuera(c, P):
        """Distancia del centro de masa al segmento entre los pies."""
        if len(P) == 1:
            q = P[0]
        else:
            ab = P[1] - P[0]
            u = np.clip((c - P[0]) @ ab / max(ab @ ab, 1e-9), 0, 1)
            q = P[0] + u * ab
        v = c - q
        d = float(np.hypot(*v))
        return d, v / max(d, 1e-9)

    def _centro(self, R, H):
        e = self.e
        return e.masa @ (H + np.einsum("nij,nj->ni", R, e.cm_loc))

    def _ejes(self, R):
        """Eje en el espacio del esqueleto de cada grado de libertad."""
        e = self.e
        A = np.empty((e.nd - 3, 3))
        A[e.lib_col.ravel() - 3] = np.swapaxes(R[e.libres], 1, 2).reshape(-1, 3)
        for j in e.bis:
            k = e.ini[j] - 3
            A[k] = R[e.padre[j]] @ (e.RR[j] @ e.eje[j])
            if e.gira[j]:
                A[k + 1] = R[j][:, 1]
        return A

    def _armar(self, t, B, ang, obj, jac=True):
        """Residuos y jacobiano. El costo usa perdida de Huber en los puntos."""
        e = self.e
        R, H = e.fk(t, B)
        nd = e.nd
        r, J, costo = [], [], 0.0
        duro, giros_duros, cerca = [], [], None
        A = self._ejes(R) if jac else None
        Hg = H[e.gj]
        curva = np.zeros((nd - 3, nd - 3)) if jac else None      # solo cuenta la mitad de arriba

        def jac_puntos(b, P):
            M = cruz(A[None], P[:, None] - Hg[None]) * e.mask[b][..., None]     # [punto, grado, 3]
            Jp = np.zeros((len(P), 3, nd))
            Jp[:, 0, 0] = Jp[:, 1, 1] = Jp[:, 2, 2] = 1
            Jp[:, :, 3:] = np.swapaxes(M, 1, 2)
            return Jp

        if obj.puntos:
            b = np.array([p[0] for p in obj.puntos])
            P = H[b] + np.einsum("nij,nj->ni", R[b], np.array([p[1] for p in obj.puntos]))
            w = np.array([p[3] for p in obj.puntos]) / e.talla
            d = P - np.array([p[2] for p in obj.puntos])
            m = np.linalg.norm(d, axis=1)
            h = HUBER * e.talla
            lin = m > h
            costo += float(np.sum(w * w * np.where(lin, 2 * h * m - h * h, m * m)))
            if jac:
                f = w * np.sqrt(np.where(lin, h / np.maximum(m, 1e-12), 1.0))
                Jp = jac_puntos(b, P)
                r.append((d * f[:, None]).ravel())
                J.append((Jp * f[:, None, None]).reshape(-1, nd))
                cerca = q = ~lin                                    # lo que ya esta a su alcance se cumple a rajatabla
                duro = [(d[q].ravel(), Jp[q].reshape(-1, nd))]
                # curvatura: como cambia el brazo de palanca al girar, con la fuerza que hace cada punto.
                # Sin esto, al estirarse del todo el cuerpo se acomoda a tientas.
                U = cruz((d * (f * f)[:, None])[:, None], A[None]) * e.mask[b][..., None]
                S = np.swapaxes(U, 1, 2).reshape(-1, nd - 3).T @ Jp[:, :, 3:].reshape(-1, nd - 3)
                curva += S
        giros = list(obj.giros)
        if self.mirada > 0:
            hd = e.id["head"]
            giros.append((hd, self.R0[hd], self.mirada))
        for b, Rd, w in giros:
            v = log_rot(R[b] @ Rd.T)
            m = float(np.linalg.norm(v))
            hh = .35
            costo += w * w * (m * m if m < hh else 2 * hh * m - hh * hh)
            if jac:
                f = w * (1.0 if m < hh else np.sqrt(hh / m))
                r.append(v * f)
                Jg = np.zeros((3, nd))
                Jg[:, 3:] = (jr_inv(-v) @ A.T) * e.mask[b]
                J.append(Jg * f)
                if w > 5 and m < hh:
                    duro.append((v, Jg)); giros_duros.append((b, Rd))
                W = A * e.mask[b][:, None]
                curva += .5 * cruz((v * (f * f))[None], W) @ W.T
        # cerca de la pose de partida (o de la propuesta del modelo)
        v = log_rot(np.swapaxes(self.anc_B[e.libres], 1, 2) @ B[e.libres])
        w = self.pesos_rig[e.libres]
        rr = (v * w[:, None]).ravel()
        dt = (t - self.anc_t) * self.peso_cadera
        costo += float(rr @ rr + dt @ dt)
        if jac:
            Jl = np.zeros((len(e.libres) * 3, nd))
            Jv = jr_inv(v) * w[:, None, None]
            Jl[e.fil_l, e.col_l] = Jv
            r.append(rr); J.append(Jl)
            Jt = np.zeros((3, nd)); Jt[[0, 1, 2], [0, 1, 2]] = self.peso_cadera
            r.append(dt); J.append(Jt)
        PL = 34.0
        sueltas = []                                         # (residuo, columnas, derivada)
        for j in e.bis:
            k, w = e.ini[j], self.pesos_rig[j]
            x = (ang[j][0] - self.anc_ang[j]) * w
            lo, hi = self.blim[j]
            th = self.ang0[j] + ang[j][0]
            ex = (min(th - lo, 0) + max(th - hi, 0)) * PL * 2
            costo += x * x + ex * ex
            filas = [(x, k, w)] + ([(ex, k, PL * 2)] if ex else [])
            if e.gira[j]:
                wg = self.rig_giro[j]
                y = ang[j][1] * wg
                ey = (min(ang[j][1] + 80 * G, 0) + max(ang[j][1] - 80 * G, 0)) * PL
                costo += y * y + ey * ey
                filas += [(y, k + 1, wg)] + ([(ey, k + 1, PL)] if ey else [])
            if jac:
                sueltas += filas
        # limites de columna, cuello, claviculas, manos y pies
        v = log_rot(B[e.lim_j])
        ex = np.minimum(v - self.lo, 0) + np.maximum(v - self.hi, 0)
        if ex.any():
            costo += float(np.sum(ex * ex)) * PL * PL
            if jac:
                Jv = jr_inv(v) * PL
                for a, c in zip(*np.nonzero(ex)):
                    k = e.ini[e.lim_j[a]]
                    sueltas.append((ex[a, c] * PL, slice(k, k + 3), Jv[a, c]))
        for j, c, Q, am, tm in self.con:
            a, tw, d, cs = self._cono(j, c, Q, R)
            ea, et = max(a - am, 0), (max(abs(tw) - tm, 0) * np.sign(tw))
            costo += (ea * ea + et * et) * PL * PL
            if jac and (ea or et):
                k, Rp = e.ini[j], R[e.padre[j]]
                Al = A[k - 3:k] @ Rp                         # ejes vistos desde el padre
                if ea:
                    sueltas.append((ea * PL, slice(k, k + 3), -(cruz(Al, d) @ c) / max(np.sin(a), 1e-3) * PL))
                if et:
                    sueltas.append((et * PL, slice(k, k + 3), (Al @ (c + d)) / max(1 + cs, 1e-2) * PL))
        if self.apoyo is not None:
            P, lim = self.apoyo
            C = H + np.einsum("nij,nj->ni", R, e.cm_loc)
            d, u = self._fuera((e.masa @ C)[:2], P)
            if d > lim:
                wb = 9.0 / e.talla
                costo += (wb * (d - lim)) ** 2
                if jac:
                    mm = e.masa[:, None] * e.mask                       # masa que mueve cada grado
                    Jc = np.zeros((3, nd)); Jc[[0, 1, 2], [0, 1, 2]] = 1
                    Jc[:, 3:] = cruz(A, mm.T @ C - mm.sum(0)[:, None] * Hg).T
                    r.append(np.array([wb * (d - lim)])); J.append((wb * (u @ Jc[:2]))[None])
                    F = np.array([u[0], u[1], 0.0]) * (wb * wb * (d - lim))
                    curva += (cruz(F[None], A) @ Jc[:, 3:]) * e.antes
        if not jac:
            return costo, R, H
        f = np.zeros((len(sueltas), nd))
        for i, (_v, col, der) in enumerate(sueltas):
            f[i, col] = der
        r.append(np.array([x[0] for x in sueltas])); J.append(f)
        duro = [q for q in duro if len(q[0])]
        self.duro = (np.concatenate([q[0] for q in duro]), np.concatenate([q[1] for q in duro])) if duro else None
        self.cerca, self.giros_duros = cerca, giros_duros
        curva = np.triu(curva)
        self.curva = curva + np.triu(curva, 1).T
        return costo, np.concatenate(r), np.concatenate(J), R, H

    def _faltan(self, t, B, obj, meta):
        """Cuanto se aparta cada exigencia dura de lo previsto por el paso recto."""
        e = self.e
        R, H = e.fk(t, B)
        c = []
        if obj.puntos:
            b = [p[0] for p in obj.puntos]
            P = H[b] + np.einsum("nij,nj->ni", R[b], np.array([p[1] for p in obj.puntos]))
            c.append((P - np.array([p[2] for p in obj.puntos]))[self.cerca].ravel())
        if self.giros_duros:
            b = [g[0] for g in self.giros_duros]
            c.append(log_rot(R[b] @ np.swapaxes(np.array([g[1] for g in self.giros_duros]), 1, 2)).ravel())
        return np.concatenate(c) - meta

    def _lleno(self, x):
        r = np.zeros(self.e.nd)
        r[self.act] = x
        return r

    def _mover(self, x):
        e = self.e
        nl = len(e.libres)
        ang = {}
        v = np.zeros((nl + 2 * len(e.bis), 3))      # todos los giros en una sola llamada
        v[:nl] = x[e.lib_col]
        for i, j in enumerate(e.bis):
            k = e.ini[j]
            a0, a1 = self.ang[j]
            a0 += x[k]
            v[nl + 2 * i] = e.eje[j] * a0
            if e.gira[j]:
                a1 += x[k + 1]
                v[nl + 2 * i + 1, 1] = a1
            ang[j] = [a0, a1]
        E = exp_rot(v)
        B = np.empty_like(self.B)
        B[e.libres] = self.B[e.libres] @ E[:nl]
        B[e.bis] = E[nl::2] @ self.B0[e.bis] @ E[nl + 1::2]
        return self.t + x[:3], B, ang

    def resolver(self, obj, pasos=12, tol=1e-5, reloj=None, limite=None):
        """Mejora la pose actual. Devuelve True si ya se asento."""
        costo, r, J, R, H = self._armar(self.t, self.B, self.ang, obj)
        listo = False
        ido = np.zeros(self.e.nd)               # lo que se movio desde el cuadro anterior
        mu = np.full(self.e.nd, self.inercia); mu[:3] *= 20
        for _ in range(pasos):
            g = J.T @ r + mu * ido
            N = J.T @ J
            N[np.diag_indices_from(N)] += mu
            NC = N
            if self.curva is not None:
                NC = N.copy()
                NC[3:, 3:] += self.curva
            act = self.act
            if len(act) < len(g):
                N, NC, g = N[act[:, None], act], NC[act[:, None], act], g[act]
            dg = np.diagonal(N).copy()
            mejoro = False
            lam0 = self.lam
            for _i in range(10):
                if _i == 4:
                    self.lam = lam0             # la curvatura no ayudo: paso clasico, que siempre baja
                M = (NC if _i < 4 else N).copy()
                M[np.diag_indices_from(M)] += self.lam * (dg * .02 + 1.0)
                if self.duro is None:
                    x = -np.linalg.solve(M, g)
                else:
                    c0, Jc = self.duro
                    Jc = Jc[:, act]
                    Z = np.linalg.solve(M, np.column_stack([g, Jc.T]))
                    x, Z = -Z[:, 0], Z[:, 1:]
                mx = float(np.abs(x).max())
                if mx > .5:
                    x *= .5 / mx
                t, B, ang = self._mover(self._lleno(x))
                if self.duro is not None:
                    # el paso recto se sale de la curva que describen los puntos fijos: volver a ella
                    meta = c0 + Jc @ x
                    K = Jc @ Z
                    K[np.diag_indices_from(K)] += 1e-9 + 1e-6 * np.trace(K) / len(K)   # puede haber seguros de sobra
                    for _k in range(2):
                        x = x - Z @ np.linalg.solve(K, self._faltan(t, B, obj, meta))
                        t, B, ang = self._mover(self._lleno(x))
                x = self._lleno(x)
                vieja = self.curva, self.duro, self.cerca, self.giros_duros
                nuevo = self._armar(t, B, ang, obj)     # casi siempre se acepta: se arma una sola vez
                c2 = nuevo[0]
                if c2 + mu @ (ido + x) ** 2 <= costo + mu @ ido ** 2:
                    mejoro = True
                    break
                self.curva, self.duro, self.cerca, self.giros_duros = vieja
                self.lam = min(self.lam * 8, 1e6)
                if limite is not None and reloj() > limite + .003:
                    break
            if not mejoro:
                listo = limite is None or reloj() <= limite + .003
                break
            self.lam = max(self.lam * .25, 1e-4)
            self.t, self.B, self.ang = t, B, ang
            baja = costo + mu @ ido ** 2
            ido = ido + x
            baja -= c2 + mu @ ido ** 2
            costo, r, J, R, H = nuevo
            if mx < tol or baja < 1e-10 * max(costo, 1e-3):
                listo = True
                break
            if reloj is not None and reloj() > limite:
                break
        self.R, self.H = R, H
        self.costo = costo
        return listo

    def lugar(self, hueso, local=(0, 0, 0)):
        return self.H[hueso] + self.R[hueso] @ np.asarray(local, float)
