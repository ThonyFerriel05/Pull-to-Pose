# Pull to Pose

Jala una mano, un pie, la cadera, el pecho o la cabeza de tu personaje y el resto del cuerpo se acomoda solo. Addon para Blender 5.1, pensado para animaciones de UEFN.

![Cinco poses hechas arrastrando puntos](imagenes/poses.png)

## Instalar

1. Descarga el `.zip` desde **Releases**.
2. En Blender: Preferencias > Complementos > Instalar desde el disco.

No necesita internet, tarjeta gráfica ni instalar nada más.

## Usar

1. Selecciona el personaje y aprieta **Posar** (tecla N, pestaña "Posar").
2. Jala un punto o el cuerpo. Al soltar se guarda la clave en el cuadro actual.
3. El cuadrito junto a cada parte la fija (lleno) o la suelta (vacío). En manos y pies se ve siempre; en cabeza, pecho, cadera, hombros, codos y rodillas aparece al pasar el mouse. También se puede desde el panel, con **Clavar todo** y **Soltar todo**.
4. Haz clic en una mano, un pie, la cabeza o la cadera para ver los aros de giro.
5. Los botones Puño, Abierta y Relajada acomodan los dedos.
6. **Repartir el arreglo** suaviza cada cambio en los cuadros vecinos que ya tienen clave, para corregir animaciones sin que se note un salto. En 0 cambia solo el cuadro actual.
7. **Al tocar al otro**: si hay otro personaje en la escena, elige qué pasa cuando lo tocas. Un cartel junto a la mano lo muestra mientras jalas.
   - **Empuja**: lo mueve y le crea sus propias claves. **Vuelve en** es lo que tarda en regresar a su animación, y **Quitar los empujones** la deja como era.
   - **Resbala**: la mano no entra, pasa por encima de su piel.
   - **Agarra**: la mano se abre al acercarse, la palma se apoya, los dedos se cierran hasta tocarlo y el pulgar va del otro lado.
   - **Atraviesa**: no choca, pero avisa cuando la mano está adentro.
8. **Sigue agarrado**: después de agarrar, la mano queda pegada a esa parte del otro durante esos cuadros, aunque ya haya claves. El cuerpo la acompaña y al final suelta de a poco.
9. **Tramo de cuadros**: elige **Desde** y **Hasta** (el gotero usa el cuadro actual) y después:
   - **Mantener agarrado**: lo que la mano toca en este cuadro sigue agarrado en todo el tramo.
   - **Acomodar las manos** / **No atravesar**: arregla las dos manos cuadro por cuadro.
   - **Limpiar claves**: deja solo la pose del principio, la del final y la actual, para posar tranquilo.
   - **Dar peso**: el cuerpo se atrasa al arrancar, se pasa al frenar y se acomoda. Los pies apoyados y las manos agarradas no se mueven.
10. **Dedos**: haz clic en una mano y acércate. Aparece un punto en cada punta: jálalo y el dedo se dobla, se estira o se abre.
11. **Pista de pelea**: no hace falta tener claves. Ponte en el cuadro en que tu personaje agarra y aprieta **Agarra cuello**. La mano va sola al cuello, los dedos se cierran y el otro reacciona. Debajo de las claves, en el editor **Dope Sheet**, aparece un bloque verde:
   - Arrástralo para cambiar cuándo pasa, o jala una punta para que dure más o menos. Al soltar se recalculan los dos personajes: verás el avance, y con Esc lo cancelas. Solo se calcula lo que cambió.
   - **Resistencia**: en 0 el otro cuelga sin fuerza; desde 30 se lleva una mano a tu brazo, y desde 60 las dos.
   - **Lo jala**: si queda lejos, cuánto se acerca el otro en vez de estirarte tú.
   - **Girar alrededor** y **Subir o bajar** corren la mano sobre el cuello.
   - Lo que retocas a mano se conserva al recalcular. **Quitar bloque** deja la animación como estaba.

Esc cancela el arrastre y Ctrl+Z deshace el último.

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
- `arrastre.py`, `puente.py`, `dedos.py`, `__init__.py`: arrastre, conexión con Blender, dedos e interfaz.

## De dónde salen los movimientos de la mano

- Cada articulación tiene su propio límite y los dedos no se doblan hacia atrás ([rangos de flexión](https://pmc.ncbi.nlm.nih.gov/articles/PMC4372184/table/tbl3)).
- La punta sigue al tramo del medio, unas 0,7 veces ([estudio](https://pmc.ncbi.nlm.nih.gov/articles/PMC2483967)).
- La mano se abre del todo cerca de los dos tercios del camino y recién después se cierra ([alcanzar y agarrar](https://pmc.ncbi.nlm.nih.gov/articles/PMC6757566)).

## Créditos

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

## Licencia

GPL-3.0-or-later. Ver [LICENSE](LICENSE).
