# Pull to Pose

Jala una mano, un pie, la cadera, el pecho o la cabeza de tu personaje y el resto del cuerpo se acomoda solo. Addon para Blender 5.1, pensado para animaciones de UEFN.

![Cinco poses hechas arrastrando puntos](imagenes/poses.png)

## Instalar

1. Descarga el `.zip` desde **Releases**.
2. En Blender: Preferencias > Complementos > Instalar desde el disco.

No necesita internet, tarjeta gráfica ni instalar nada más.

## Usar

1. Selecciona el personaje y aprieta **Posar** (tecla N, pestaña "Posar"). Arriba del panel, una línea te dice qué hacer en cada momento.
2. Jala un punto o el cuerpo. Al soltar se guarda la clave en el cuadro actual.
3. **Para agarrar del cuello**: lleva una mano al cuello del otro. Cuando el aro se pone verde, suelta. La mano se acomoda sola, los dedos se cierran y el otro reacciona. No hace falta tener claves. También puedes usar el botón **Agarra cuello**.
4. En el editor **Dope Sheet** aparece un bloque verde. Arrástralo para cambiar cuándo pasa, o jala una punta para que dure más o menos.
5. **Resistencia** es cuánta fuerza hace el otro: en 0 cuelga; desde 30 se lleva una mano a tu brazo, y desde 60 las dos. Debajo eliges con qué mano agarra.
6. Cuando cambias algo, la pelea se actualiza sola. Verás el avance, y con Esc lo cancelas. Lo que retocas a mano se conserva. El tacho de basura quita el agarre y deja la animación como estaba.
7. Haz clic en una mano y aparecen **Puño**, **Abierta** y **Relajada**. Si te acercas, verás un punto en cada dedo: jálalo para doblarlo, estirarlo o abrirlo.
8. El cuadrito junto a cada parte la fija (lleno) o la suelta (vacío). Los aros giran la parte elegida.

**Huesos anchos** cambia los huesos delgados de los dos personajes por anchos, también fuera de Posar. Al posar, el hueso bajo el mouse se pone verde y lo puedes jalar. Cambia solo cómo se ven: pasan igual a UEFN.

### Mover al personaje entero

Debajo de cada personaje hay un círculo en el piso; el triángulo muestra hacia dónde mira.

- Arrastra el **círculo** para moverlo entero y la **bolita** de la espalda para girarlo. La pose no cambia.
- En el panel eliges si mueve **Toda la animación** o solo **Este cuadro**, para que avance de un cuadro a otro.
- Si hay un agarre, los dos se vuelven a acomodar solos.
- No agrega huesos. Si el personaje tiene una raíz (`root`) animada, mueve esa; si no, la cadera.

### Revisar para UEFN

Este botón mira si la escena está lista para pasar con `pase_uefn`. Revisar no cambia nada.

- Avisa si falta terminar el cálculo, si la escena no va a 30 cuadros por segundo, si un agarre queda cortado, si cambió el tamaño o los huesos, y si hay giros bruscos.
- El rango y los 30 cuadros se arreglan con un clic. **Ir al cuadro** te lleva a un giro brusco.
- Si guardas antes de que termine el cálculo, te pide guardar otra vez.

### Ajustes de este agarre

- **Agarra en** y **Suelta en**: los cuadros en que empieza y termina.
- **Lo jala**: si queda lejos, cuánto se acerca el otro en vez de estirarte tú.
- **Girar alrededor** y **Subir o bajar** corren la mano sobre el cuello.

### Más opciones

Esta sección está cerrada, para que no estorbe.

- **Al tocar al otro**: qué pasa cuando lo tocas al posar.
  - **Agarrar al soltar en el cuello**: apágalo si quieres acercar la mano sin que agarre.
  - **Empuja**: lo mueve y le crea sus propias claves. **Vuelve en** es lo que tarda en regresar a su animación, y **Quitar los empujones** la deja como era.
  - **Resbala**: la mano no entra, pasa por encima de su piel.
  - **Agarra**: la palma se apoya y los dedos se cierran hasta tocarlo. **Sigue agarrado** es cuántos cuadros queda pegada.
  - **Atraviesa**: no choca, pero avisa cuando la mano está adentro.
- **Partes fijas**: lo mismo que los cuadritos, con **Clavar todo** y **Soltar todo**.
- **Arreglar varios cuadros**: elige **Desde** y **Hasta** (el gotero usa el cuadro actual).
  - **Suavizar a cada lado** reparte cada cambio en las claves vecinas. En 0 cambia solo el cuadro actual.
  - **Mantener agarrado**: lo que la mano toca en este cuadro sigue agarrado en todo el tramo.
  - **Acomodar las manos** / **No atravesar**: arregla las dos manos cuadro por cuadro.
  - **Limpiar claves**: deja solo la pose del principio, la del final y la actual.
  - **Dar peso**: el cuerpo se atrasa al arrancar, se pasa al frenar y se acomoda.

Esc cancela el arrastre y Ctrl+Z deshace el último.

### Poses fijas

El cuadro que jalas queda fijo, con un rombo en la línea de tiempo. Si después jalas otro cuadro, esa pose no se mueve.

- No deja jalar cuadros pegados a una pose fija: ofrece ir más adelante o editar la fija. **Cuadros entre poses** cambia la distancia (6; en 1 se apaga).
- Un clic en el rombo suelta la pose.
- El panel muestra el tiempo en segundos.

### Quitar un salto

Si en un cuadro una parte queda en otro lado, el panel dice **Salto en el (cuadro)**. **Quitar el salto** deja esa pose como está y hace que los cuadros de al lado la acompañen.

### Golpe

1. Selecciona al que pega y ve al cuadro donde tiene que pegar.
2. Aprieta **Golpe**. Prepara unos 10 cuadros antes, pega en ese cuadro y el otro reacciona.
3. Elige cabeza, pecho o panza; recto, gancho o hacia arriba; y la fuerza. Se vuelve a calcular solo.
4. Arrastra el bloque rojo para cambiar cuándo pega. También funciona con un agarre puesto.

## Requisitos

- Blender 5.1 o más nuevo.
- Un esqueleto con nombres de Unreal: `pelvis`, `spine_01` a `spine_05`, `neck_01`, `neck_02`, `head`, y `clavicle`, `upperarm`, `lowerarm`, `hand`, `thigh`, `calf`, `foot` con `_l` y `_r`.

El addon no agrega huesos ni restricciones y no estira los huesos.

## Cómo funciona

- `cuerpo.py`: cálculo de cuerpo entero (IK) en numpy.
- `natural.py` y `natural.npz`: modelo pequeño entrenado con capturas de movimiento reales, que propone cómo acompaña el resto del cuerpo.
- `reparto.py`: reparte cada arreglo en los cuadros vecinos.
- `choque.py`: contacto con el otro personaje, medido sobre su malla, y sus claves.
- `agarre.py`: manos que resbalan o agarran sin atravesar, en vivo y por tramo.
- `peso.py`: inercia del torso, la cabeza, los brazos y la cadera.
- `golpe.py`: el bloque Golpe: preparar, pegar, volver y la reacción del otro.
- `fijas.py`: las poses fijas y la distancia entre ellas.
- `salto.py`: encuentra y quita saltos de un solo cuadro.
- `uefn.py` y `esqueletos.py`: la revisión para UEFN y los huesos que espera.
- `huesos.py`: el dibujo de los huesos anchos.
- `piso.py`: el círculo que mueve y gira al personaje entero.
- `arrastre.py`, `puente.py`, `dedos.py`, `__init__.py`: arrastre, conexión con Blender, dedos e interfaz.

## De dónde salen los movimientos de la mano

- Cada articulación tiene su propio límite y los dedos no se doblan hacia atrás ([rangos de flexión](https://pmc.ncbi.nlm.nih.gov/articles/PMC4372184/table/tbl3)).
- La punta sigue al tramo del medio, unas 0,7 veces ([estudio](https://pmc.ncbi.nlm.nih.gov/articles/PMC2483967)).
- La mano se abre del todo cerca de los dos tercios del camino y recién después se cierra ([alcanzar y agarrar](https://pmc.ncbi.nlm.nih.gov/articles/PMC6757566)).

## Créditos

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

## Licencia

GPL-3.0-or-later. Ver [LICENSE](LICENSE).
