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
7. **Empujar al otro**: si hay otro personaje en la escena, lo que jalas lo empuja y le crea sus propias claves. Solo cuenta lo que entra de más, así que un agarre no se rompe. **Vuelve en** es lo que tarda en regresar a su animación, y **Quitar los empujones** la deja como era.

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
- `arrastre.py`, `puente.py`, `dedos.py`, `__init__.py`: arrastre, conexión con Blender, dedos e interfaz.

## Créditos

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

## Licencia

GPL-3.0-or-later. Ver [LICENSE](LICENSE).
