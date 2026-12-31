"""El bloque Golpe: uno prepara, pega y vuelve; el otro acusa el golpe segun donde y con cuanta fuerza le dan. Una clave por cuadro para los dos."""
import math
import numpy as np
from . import cuerpo as C, agarre, dedos, pelea
from .agarre import _s, _liso, _entre

CARGA, VUELVE = 4, 11                                       # cuadros antes del impacto en que el puno esta mas atras, y lo que tarda en volver
# donde pega: (hueso, a que altura de ese hueso, huesos cuya piel cuenta)
DONDE = {"CABEZA": ("head", .45, ("head",)), "PECHO": ("spine_05", .1, ("spine_03", "spine_04", "spine_05")), "PANZA": ("spine_02", .3, ("spine_01", "spine_02", "spine_03"))}
COLUMNA = ["pelvis"] + ["spine_%02d" % i for i in range(1, 6)] + ["neck_01", "neck_02", "head"]
CEDE = {"head": .5, "neck_02": .26, "neck_01": .26, "spine_05": .11, "spine_04": .11, "spine_03": .11, "spine_02": .09, "spine_01": .09, "pelvis": .06}
ATRASA = {"head": .3, "neck_02": .1, "neck_01": .12, "spine_05": .13, "spine_04": .13, "spine_03": .1}      # lo que queda por encima del golpe se dobla al reves


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _plano(v, arriba):
    return _unit(v - (v @ arriba) * arriba)


def _girar(yo, t, G, corrido, pies, doblar=None):
    """Suma giros (en el espacio del esqueleto) y un corrido de la cadera, sin pasar los limites y con los pies donde pisaban."""
    e = yo.e
    t0, B0 = yo.pose(t)
    R, H = e.fk(t0, B0)
    B, g = B0.copy(), np.einsum("nji,nj->ni", R, G)
    for j in range(e.n):
        if j not in e.bis and np.abs(g[j]).max() > 0:
            B[j] = B0[j] @ C.exp_rot(g[j][None])[0]
    for j, a in (doblar or {}).items():
        lo, hi = e.bis_lim[j]
        q = C.mat_quat(B0[j][None])[0]
        ya = (2 * math.atan2(float(q[1:] @ e.eje[j]), float(q[0])) + math.pi) % (2 * math.pi) - math.pi
        if lo < ya < hi:
            B[j] = pelea._gira(e.eje[j], min(max(a, lo - ya), hi - ya)) @ B0[j]
    sol, m = C.Solucion(e, t0, B0), e.lim_j
    B[m] = C.exp_rot(np.clip(C.log_rot(B[m]), sol.lo, sol.hi))
    if not pies:
        yo.poner(t, t0 + corrido, B)
        return
    sol = C.Solucion(e, t0 + corrido, B)
    o = C.Objetivo()
    pelea._pisar(e, sol, pies, R, H, o, sol)
    sol.mirada = 0.0
    for _ in range(3):
        if sol.resolver(o, 10, tol=5e-4):
            break
    yo.poner(t, sol.t, sol.B)


def _puno(yo, lado):
    """(dedos cerrados, si es un puno). Una mano con otros dedos, como una garra, pega abierta."""
    m = yo.manos[lado]
    if all(n in yo.arm.data.bones for n in dedos.nombres(lado)):
        g = {n: np.array(q.to_matrix()) for n, q in dedos.calcular(yo.arm, lado, "PUNO").items()}
        return {n: g[n] for n in m.leer(yo.arm) if n in g}, True
    return m.abierta(), False


def _puntos(m, G):
    """La piel de la mano ya cerrada, vista desde la mano."""
    P, raiz = [m.palma], m._raices(np.eye(3), np.zeros(3), G)
    for d in m.dedos:
        Rp, pp = raiz[d[0]]
        for n in d:
            L = m.hay[n]
            pp, Rp = pp + Rp @ L[:3, 3], Rp @ L[:3, :3] @ G[n]
            P.append(m.puntos[n] @ Rp.T + pp)
    return np.concatenate(P)


def _mano(m, hacia, palma):
    """Giro de la mano con los nudillos hacia un lado y la palma hacia otro."""
    y = np.array([0.0, 1.0, 0.0])
    c = _unit(m.cara - (m.cara @ y) * y)
    n = _unit(palma - (palma @ hacia) * hacia)
    return np.stack([hacia, n, np.cross(hacia, n)], 1) @ np.stack([y, c, np.cross(y, c)], 1).T


def _tramo(t, puntos):
    """Valor suave entre (cuadro, valor)."""
    if t <= puntos[0][0]:
        return puntos[0][1]
    for (a, x), (b, y) in zip(puntos, puntos[1:]):
        if t <= b:
            return x + (y - x) * _s((t - a) / (b - a))
    return puntos[-1][1]


def _golpe_en(yo, el, t, lado, donde, forma, G):
    """Donde y como llega la mano: (giro, lugar, direccion, punto tocado, adelante, costado, arriba)."""
    m, e = yo.manos[lado], yo.e
    F = yo.campo(t, el)
    hueso, alto, partes = DONDE[donde]
    M = F.huesos[el.R.id[hueso]]
    esc = float(np.linalg.norm(M[:3, 1]))
    c = M[:3, 3] + M[:3, 1] * (alto if forma != "ARRIBA" or donde != "CABEZA" else .15) * el.arm.data.bones[hueso].length
    H = yo.fk(t)[1]
    hombro, otro = H[e.id["upperarm_" + lado]], H[e.id["upperarm_" + ("r" if lado == "l" else "l")]]
    arriba = _unit(yo.Mi[:3, :3] @ np.array((0.0, 0.0, 1.0)))
    ade = _plano(c - (hombro + otro) / 2, arriba)
    cos = _unit(np.cross(ade, arriba))
    cos = cos if cos @ (hombro - otro) > 0 else -cos
    if forma == "RECTO":
        d, palma = _unit(c - hombro), -arriba * .5 - cos          # casi de canto: con la palma del todo abajo el codo salta
    elif forma == "GANCHO":
        d, palma = _unit(-cos * .85 + ade * .5 + arriba * .04), -arriba * .7 - ade * .7
    else:
        d, palma = _unit(arriba * .8 + ade * .55 - cos * .1), -ade
    R = _mano(m, d, palma)
    P = _puntos(m, G) @ R.T
    piel = F.solo({el.R.id[h] for h in partes} | {i for h in partes[-1:] if h == "head" for i in _hijos(el.R, h)})
    piel = piel if len(piel.V) >= 8 else F
    p = c - d * .7 * esc - P[P @ d > (P @ d).max() - .02].mean(0)      # los nudillos apuntan al centro
    for _ in range(30):
        pelea.respirar()
        s = float(piel.mide(P + p)[0].min())
        if s < -.004 or s > 5:
            break
        p = p + d * max(s * .8, .002)
        if (p - c) @ d > .3 * esc:                          # paso de largo: no habia piel en el camino
            break
    toca = P + p
    return R, p, d, toca[int(np.argmin(piel.mide(toca)[0]))], ade, cos, arriba


def _hijos(R, h):
    r = {R.id[h]}
    for i in range(R.n):
        if R.padre[i] in r:
            r.add(i)
    return r


def _pulso(x, largo):
    """Como se mueve lo golpeado: sale de una, vuelve despacio y se pasa apenas."""
    if x <= 0:
        return 0.0
    return 1.25 * _s(x / 3.5) * math.exp(-x / (largo / 2.1)) * math.cos(2 * math.pi * x / (largo * 2.3))


def acusar(yo, donde, toca, d, fuerza, c0, c1):
    """El que recibe. toca y d: lugar y direccion del golpe en su espacio. Lo que esta debajo del golpe cede hacia atras y lo de arriba se atrasa."""
    e, largo = yo.e, max(c1 - c0, 6)
    ts = list(range(c0 + 1, c1 + pelea.SUELTA + 1))
    pies = yo.apoyados(ts)
    arriba = _unit(yo.Mi[:3, :3] @ np.array((0.0, 0.0, 1.0)))
    hasta = COLUMNA.index(DONDE[donde][0])
    H0 = yo.fk(c0)[1]
    tau = {}
    for i, h in enumerate(COLUMNA):
        j = e.id[h]
        if i <= hasta:
            x = np.cross(toca - H0[j], d) / (.22 * e.talla)
            tau[j] = x * min(1.0, 1.25 / (np.linalg.norm(x) + 1e-9)) * CEDE[h]
        else:
            tau[j] = -np.cross(arriba, d) * ATRASA.get(h, 0) * (1.35 if donde == "PANZA" else 1.0)
    piso = d - (d @ arriba) * arriba
    for t in ts:
        pelea.respirar()
        x, fin = t - c0, 1 - _s((t - c1) / pelea.SUELTA)
        R, H = yo.fk(t)
        G, doblar = np.zeros((e.n, 3)), {}
        for i, h in enumerate(COLUMNA):
            G[e.id[h]] = tau[e.id[h]] * fuerza * _pulso(x - .45 * abs(hasta - i), largo) * fin
        q = _pulso(x - 1.5, largo) * fuerza * fin
        for s in C.LADOS:                                   # los brazos se quedan atras y se sacuden
            j = e.id["upperarm_" + s]
            G[j] += np.cross(R[j][:, 1], -d) * .38 * q
            doblar[e.id["lowerarm_" + s]] = .3 * q
        k = _pulso(x - .5, largo) * fuerza * fin * e.talla
        apoyo = max(pies[t].values(), default=0.0)
        corrido = piso * (.10 if donde == "CABEZA" else .15) * k * (1.8 - .8 * apoyo) - arriba * .045 * abs(k) * apoyo + arriba * max(float(d @ arriba), 0) * .05 * k
        _girar(yo, t, G, corrido, pies[t], doblar)


def golpea(q, yo, el, tienen):
    yo.de_puntas = el.de_puntas = True
    try:
        return _golpea(q, yo, el, tienen)
    finally:
        yo.de_puntas = el.de_puntas = False


def _golpea(q, yo, el, tienen):
    """Calcula un golpe. tienen: agarres que ya hay, [(quien, lado, a quien, hueso, desde, hasta, es el que agarra)]. Devuelve lo mismo que pelea.agarra."""
    c0, c1, aviso, e = q["desde"], max(q["hasta"], q["desde"] + 6), [], yo.e
    ini, fin = c0 - pelea.LLEGA, c0 + 3 + VUELVE
    f, forma, donde = q["fuerza"], q["forma"], q["donde"]
    fuerza_real = f * (1.35 - .9 * q["aguante"])
    usa = {l: (g, True) for a, l, _b, _h, x, y, g in tienen if a is yo and x <= c0 + 3 and y >= ini}
    if q["mano"] in C.LADOS:
        lado = q["mano"]
    else:                                                   # una mano libre; si no hay, la que solo se defendia
        F, H = yo.huesos_de(c0, el), yo.fk(c0)[1]
        c = F[el.R.id[DONDE[donde][0]]][:3, 3]
        lado = min(C.LADOS, key=lambda l: (2 if usa.get(l, (0, 0))[0] else 1 if l in usa else 0, np.linalg.norm(H[e.id["upperarm_" + l]] - c)))
    tienen = [x for x in tienen if not (x[0] is yo and x[1] == lado)]
    todo = range(ini, max(fin, c1 + pelea.SUELTA) + 1)
    como = [{t: pelea._rel(a.huesos_de(t, b)[b.R.id[h]], *(z[a.e.id["hand_" + l]] for z in a.fk(t))) for t in todo if x <= t <= y} for a, l, b, h, x, y, _g in tienen]
    m, j = yo.manos[lado], e.id["hand_" + lado]
    G, _es = _puno(yo, lado)
    ts = list(range(ini, fin + 1))
    pies = yo.apoyados(ts)
    antes = {t: yo.fk(t) for t in ts}
    _R, _p, d, _t, ade, cos, arriba = _golpe_en(yo, el, c0, lado, donde, forma, G)
    # 1. el cuerpo: gira para cargar y descarga hacia adelante
    tc, eje, ladea = c0 - CARGA, np.cross(cos, ade), np.cross(arriba, ade)
    atras, meter = {"RECTO": (.38, .55), "GANCHO": (.6, .75), "ARRIBA": (.34, .45)}[forma]
    k = .55 + .45 * f
    H = yo.fk(c0)[1]                                        # si ya estan pegados, no se echa encima: pega con el giro
    brazo = sum(e.largo[e.id[b + lado]] for b in ("upperarm_", "lowerarm_"))
    lugar = min(1.0, max(0.0, (float(np.linalg.norm(_t - H[e.id["upperarm_" + lado]])) / brazo - .6) / .4))
    for t in ts:
        pelea.respirar()
        g = _tramo(t, ((ini, 0), (tc, -atras), (c0 + 1, meter), (c0 + 4, meter * .9), (fin, 0))) * k
        i = _tramo(t, ((ini, 0), (tc, -.35), (c0 + 1, 1), (c0 + 4, .9), (fin, 0))) * k * lugar
        a = _tramo(t, ((ini, 0), (tc, 1), (c0, -.25), (fin, 0))) * (1.0 if forma == "ARRIBA" else .3)
        X = np.zeros((e.n, 3))
        X[0] = eje * g * .25
        for n in range(1, 6):
            X[e.id["spine_%02d" % n]] = eje * g * .15 + ladea * (.035 * i + .03 * a)
        for h in ("neck_01", "neck_02", "head"):            # la mirada sigue en el otro
            X[e.id[h]] = -eje * g * .28 - ladea * .03 * i
        _girar(yo, t, X, (ade * .07 * i - arriba * .07 * a) * e.talla, pies[t])
    # 2. donde llega la mano; lo que falta lo pone el cuerpo echandose adelante
    R1, p1, d, toca, ade, cos, arriba = _golpe_en(yo, el, c0, lado, donde, forma, G)
    for _ in range(2):
        falta = p1 - pelea._brazo(yo, c0, lado, R1, p1).H[j]
        if np.linalg.norm(falta) < .008:
            break
        falta *= min(1.0, .45 * e.talla / np.linalg.norm(falta))
        pelea.correr(yo, ts, {t: falta * 1.1 * _tramo(t, ((tc - 1, 0), (c0, 1), (c0 + 3, .9), (fin, 0))) for t in ts})
    if np.linalg.norm(p1 - pelea._brazo(yo, c0, lado, R1, p1).H[j]) > .05 * e.talla:
        aviso.append("lejos")
    # 3. el otro lo acusa
    X = np.linalg.inv(el.M) @ yo.M
    de = _unit(X[:3, :3] @ d)
    if "lejos" not in aviso:
        acusar(el, donde, X[:3, :3] @ toca + X[:3, 3], de, fuerza_real, c0, c1)
    # 4. el camino de la mano
    Hc = yo.fk(tc)[1]
    h, L = Hc[e.id["upperarm_" + lado]], e.talla
    if forma == "RECTO":
        pc, Rc = h + (-ade * .02 + cos * .07 - arriba * .13) * L, _mano(m, _unit(ade * .75 + arriba * .6), -cos)
    elif forma == "GANCHO":
        pc, Rc = h + (cos * .33 - ade * .02 - arriba * .05) * L, _mano(m, _unit(ade * .75 + cos * .5), -arriba - cos * .3)
    else:
        pc, Rc = h + (cos * .1 - ade * .02 - arriba * .42) * L, _mano(m, _unit(ade * .8 - arriba * .4), arriba)
    arco = {"RECTO": np.zeros(3), "GANCHO": cos * .13 * L, "ARRIBA": -arriba * .1 * L}[forma]
    sigue, P, metas = d * .07 * f * L, _puntos(m, G) @ R1.T, {}
    for t in ts:
        R0, H0 = (z[j] for z in yo.fk(t))
        if t <= tc:
            metas[t] = pelea._mezcla(R0, H0, Rc, pc, _s((t - ini) / (tc - ini)))
        elif t <= c0:
            w = ((t - tc) / (c0 - tc)) ** 1.7               # acelera hasta el final: no frena antes de pegar
            R, _x = pelea._mezcla(Rc, pc, R1, p1, (t - tc) / (c0 - tc))        # la muneca gira pareja, no toda junta al final
            metas[t] = R, pelea._mezcla(Rc, pc, R1, p1, w, arco * math.sin(math.pi * w))[1]
        else:
            w = min(1.0, (t - c0) / 3)
            p = p1 + sigue * w * (2 - w)
            if t <= c0 + 5:                                 # si el otro todavia esta en el camino, no se le mete
                s = float(yo.campo(t, el).cerca(p, m.radio + .25).mide(P + p)[0].min())
                p = p + d * min(0.0, s + .006)
            metas[t] = pelea._mezcla(R1, p, R0, H0, _s((t - c0 - 2) / (fin - c0 - 2)))
    sale = {}
    for paso in (1, -1):
        previa, t = (None, c0) if paso > 0 else (sale[c0][0], c0 - 1)
        while ini <= t <= fin:
            sol = pelea._brazo(yo, t, lado, *metas[t], previa)
            previa = (C.log_rot(np.swapaxes(sol.B0, 1, 2) @ sol.B), sol.ang)
            sale[t] = (previa, sol)
            t += paso
    g = np.array([sale[t][0][0] for t in ts])
    # de la carga al impacto el brazo se abre parejo, articulacion por articulacion: asi ni el codo ni el hombro saltan al pegar
    A, Z, brazo = sale[tc][1], sale[c0][1], [e.id[b + lado] for b in ("clavicle_", "upperarm_", "lowerarm_", "hand_")]
    for t in range(tc + 1, c0):
        w, B0 = ((t - tc) / (c0 - tc)) ** 1.35, sale[t][1].B0
        for k in brazo:
            if k in e.bis:
                a0, a1 = (x + (y - x) * w for x, y in zip(A.ang[k], Z.ang[k]))
                B = C.exp_rot((e.eje[k] * a0)[None])[0] @ B0[k] @ C.exp_rot(np.array([[0.0, a1, 0.0]]))[0]
            else:
                B = A.B[k] @ C.exp_rot(C.log_rot((A.B[k].T @ Z.B[k])[None]) * w)[0]
            g[t - ini, k] = C.log_rot((B0[k].T @ B)[None])[0]
    for i in range(1, len(ts)):                             # el mismo giro puede escribirse de dos formas: se usa la que sigue al cuadro anterior
        n = np.linalg.norm(g[i], axis=1, keepdims=True)
        otra = g[i] * (1 - 2 * math.pi / np.maximum(n, 1e-6))
        cual = (n[:, 0] > 1.5) & (np.linalg.norm(otra - g[i - 1], axis=1) < np.linalg.norm(g[i] - g[i - 1], axis=1))
        g[i][cual] = otra[cual]
    suave = _liso(g, ts, 1.0)
    for i, t in enumerate(ts):
        s = sale[t][1]
        x = min(1.0, (c0 - t) / 2 if t < c0 else max(0, t - c0 - 1) / 2) * min(1.0, i / 2, (len(ts) - 1 - i) / 2)      # suave en el camino, exacto al pegar
        borde = _s(i / 3) * _s((len(ts) - 1 - i) / 3)
        yo.poner(t, s.t0, s.B0 @ C.exp_rot((g[i] * (1 - x) + suave[i] * x) * (borde if i < 3 or i > len(ts) - 4 else 1)))
    for t in ts:
        yo.dedos.setdefault(t, {}).update(_entre(yo.giros_dedos(t, lado), G, _tramo(t, ((ini, 0), (tc, 1), (c0 + 5, 1), (fin, 0)))))
    # 5. los que ya se tenian agarrados siguen agarrados
    for (a, l, b, h, _x, _y, _g), rel in zip(tienen, como):
        jj, metas = a.e.id["hand_" + l], {t: pelea._pega(a.huesos_de(t, b)[b.R.id[h]], r) for t, r in rel.items()}
        if not metas or max(np.linalg.norm(p - a.fk(t)[1][jj]) for t, (_r, p) in metas.items()) < .002:
            continue
        tt, soles = sorted(metas), {}
        for vuelta in range(3):
            previa = None
            for t in tt:                                    # cada cuadro sigue al anterior: el codo no salta
                sol = soles[t] = pelea._brazo(a, t, l, *metas[t], previa)
                previa = (C.log_rot(np.swapaxes(sol.B0, 1, 2) @ sol.B), sol.ang)
            falta = np.array([metas[t][1] - soles[t].H[jj] for t in tt])
            if vuelta == 2 or np.linalg.norm(falta, axis=1).max() < .01:
                break
            pelea.correr(a, tt, dict(zip(tt, _liso(falta, tt, 1.5))))      # el brazo solo no llega: el cuerpo acompana, de a poco
        for t in tt:
            a.poner(t, soles[t].t, soles[t].B)
    return {"lado": lado}, aviso, (ini, c1 + pelea.SUELTA), []
