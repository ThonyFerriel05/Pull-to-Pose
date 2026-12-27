"""Un arrastre completo, sin interfaz: que se pide al calculo segun la parte que se jala."""
import time
import numpy as np
from . import cuerpo as C, puente

MIEMBROS = ("hand_l", "hand_r", "foot_l", "foot_r")
TRONCO = ("head", "spine_05", "pelvis")
MEDIOS = ("upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "calf_l", "calf_r")      # hombros, codos y rodillas
FIJABLES = MIEMBROS + TRONCO + MEDIOS
INERCIA = 3.0           # las partes que no se jalan no pueden cambiar de golpe entre cuadros
ASENTADO = 0.004            # radianes: por debajo de esto ya no se nota
PRESUPUESTO = 0.009         # segundos de calculo por actualizacion


def quieto(o, m, j, R, H):
    """Pide que la parte m se quede donde esta. Codos, rodillas y hombros pueden girar en su lugar."""
    o.punto(j, (0, 0, 0), H[j], C.PESO_FIJO)
    if m not in MEDIOS:
        o.giro(j, R[j], C.PESO_FIJO_GIRO)


class Arrastre:
    def __init__(self, arm, hueso, local, fijos, girar=False, natural=None):
        self.e = e = puente.esqueleto(arm)
        self.s = s = C.Solucion(e, *puente.leer(arm, e))
        self.j = e.id[hueso]
        self.hueso, self.local, self.girar = hueso, np.array(local, float), girar
        s.inercia = INERCIA
        self.fijos = [m for m in FIJABLES if fijos.get(m) and m != hueso]
        self.p0 = s.lugar(self.j, self.local)
        self.R0 = s.R0[self.j].copy()
        self.destino, self.giro = self.p0.copy(), self.R0.copy()
        self.meta = self.p0.copy()              # adonde apunta el mouse; destino llega ahi en tramos cortos
        self.quieto = True
        self.t, self.B, self.H, self.esperas = s.t, s.B, s.H, 0     # la pose que se muestra
        self.natural = natural
        self.giro_mano = None                   # al agarrar algo, hacia donde tiene que mirar la palma
        # un brazo o una pierna que nadie jala ni fija va con el cuerpo: asi no se sacude
        libres = []
        for lado in ("_l", "_r"):
            for cadena in (("clavicle", "upperarm", "lowerarm", "hand"), ("thigh", "calf", "foot")):
                k = 0                           # hasta que hueso de la cadena hace falta calcular
                if hueso[-2:] == lado and hueso[:-2] in cadena:
                    k = 1 if hueso[:-2] == "upperarm" and not self.local.any() else len(cadena)
                for i, b in enumerate(cadena):
                    if b + lado in self.fijos:  # de un codo o un hombro fijo importa el lugar, no su giro
                        k = max(k, i if b + lado in MEDIOS else i + 1)
                libres += [b + lado for b in cadena[k:]]
        s.soltar(libres)
        if girar:
            s.pesos_rig[self.j] *= .25
        if hueso == "head" and girar:
            s.mirada = 0.0
        if not self.fijos:                      # en el aire: el cuerpo no se va detras de cada parte
            s.pesos_rig[0] *= 2.5
            s.peso_cadera *= 2.5
        pies = [m for m in self.fijos if m.startswith("foot") and s.H0[e.id[m], 2] < .22 * e.talla]
        libre_de_peso = hueso in ("pelvis", "thigh_l", "thigh_r") or any(m.startswith("hand") or m in TRONCO for m in self.fijos)
        s.poner_apoyo([s.H0[e.id[m]] for m in pies] if pies and not libre_de_peso else None)

    def objetivo(self):
        e, s, o = self.e, self.s, C.Objetivo()
        for m in self.fijos:
            quieto(o, m, e.id[m], s.R0, s.H0)
        if self.girar:
            o.giro(self.j, self.giro, C.PESO_GIRAR)
            o.punto(self.j, (0, 0, 0), s.H0[self.j], C.PESO_JALAR if self.hueso != "head" else 12.0)
        else:
            medio = self.hueso[:-2] in ("lowerarm", "calf", "upperarm", "thigh") and (self.hueso[:-2] != "upperarm" or self.local.any())   # codos y rodillas acomodan, no arrastran
            o.punto(self.j, self.local, self.destino, C.PESO_JALAR * (.45 if medio else 1))
            if self.giro_mano is not None:
                o.giro(self.j, self.giro_mano, 8.0)
            if self.hueso.startswith("foot"):
                o.giro(self.j, s.R0[self.j], 1.0)
        return o

    def mover(self, destino=None, giro=None):
        if destino is not None:
            self.meta = np.asarray(destino, float)
        if giro is not None:
            self.giro = np.asarray(giro, float)
        self.quieto = False
        return self.seguir()

    def seguir(self, presupuesto=PRESUPUESTO):
        antes = self.s.B.copy(), self.s.t.copy()
        fin = time.perf_counter() + presupuesto
        listo = False
        for _ in range(8):
            d = self.meta - self.destino
            n, tramo = np.linalg.norm(d), .15 * self.e.talla
            falta = n > tramo
            nuevo = n > 0 or self.girar
            self.destino = self.destino + d * (tramo / n) if falta else self.meta.copy()
            if self.natural is not None and nuevo:
                self.natural.proponer(self)
                if "pelvis" in self.fijos:
                    self.s.anc_t, self.s.anc_B[0] = self.s.t0.copy(), self.s.B0[0]
                self.s.seguir_guia()
            listo = self.s.resolver(self.objetivo(), 2 if falta else 10, tol=ASENTADO, reloj=time.perf_counter, limite=fin) and not falta
            if not falta or time.perf_counter() > fin:
                break
        cambio = max(np.abs(self.s.B - antes[0]).max(), np.abs(self.s.t - antes[1]).max())
        # nunca se muestra una pose a medio resolver: se espera al proximo cuadro (tres como mucho)
        self.quieto = listo or (cambio < 0.003 and not falta)
        if self.quieto or falta or self.esperas >= 3:
            self.t, self.B, self.H, self.esperas = self.s.t, self.s.B, self.s.H, 0
        else:
            self.esperas += 1
        return cambio

    def terminar(self):
        """Al soltar: deja la pose asentada."""
        self.s.inercia = 0.05
        for _ in range(12):
            self.seguir(.03)
            if self.quieto:
                break
        self.t, self.B, self.H = self.s.t, self.s.B, self.s.H
