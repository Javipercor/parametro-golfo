# Tres líneas para mejorar Cauce Léxico en una GB10

Investigación de **Grok 4.7**, revisada por Codex para concretar los experimentos. Referencia del [29 de diciembre de 2026](https://github.com/cervanteslabs/parametro-golfo/blob/2cccc45ba23cb4e25c5417986c746a3dc6fe6f10/leaderboard/LEADERBOARD.md). La [guía de ejecución](README.md) contiene los comandos y el [estudio de los diez mejores envíos](top-10-grok.md) detalla las arquitecturas.

## Qué queremos averiguar

Cauce Léxico registra **1,0386759258 BPB** en la semilla 101, sin verificar en la clasificación. Para batir esa marca hay que bajar de ese valor sin redondear. Llegar a **1,0350** exige reducir al menos 0,003676 BPB. Es una meta de investigación. Una ganancia menor puede ser útil si se reproduce con otras semillas.

| Pregunta | Comparación principal | Por qué interesa | Principal riesgo |
|---|---|---|---|
| ¿Mejora el agregado al dar más peso a las tres lenguas con menos datos? | `idiomas − control` | Ajusta el peso de la pérdida con coste casi nulo | El castellano puede perder más de lo que ganan las otras tres juntas en la métrica ponderada. |
| ¿Ayuda reconocer una secuencia exacta que ya apareció? | `idiomas-copia − idiomas` y control congelado | Aprovecha el puntero aprendido y permite una prueba sin entrenar | Puede reforzar la continuación equivocada, sobre todo en texto repetitivo con fechas o cifras distintas. |
| ¿Se aprovecha mejor la capacidad del tronco? | `normuon − control` y, por separado, `valores − control` | Cambia la distribución del paso entre filas o el acceso de la atención a señales tempranas | Puede alterar una representación que ya funciona o desestabilizar la segunda mitad. |

En todas las comparaciones **un delta negativo favorece a la variante**. El primer término siempre es el candidato. Los efectos de entrenamiento se estiman con las ramas locales. Comparar únicamente contra los pesos publicados mezclaría los cambios que buscamos con hardware, versiones, redondeo y trayectoria de entrenamiento.

## Diseño común

El [control de EduardGilM](https://github.com/cervanteslabs/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce) usa 12 capas de 768 canales, atención XSA y puertas, memoria de pares, generación y copia. Sus pesos de inferencia son el promedio móvil de los pesos de entrenamiento. Se mantienen los 20.000 pasos de 25 filas, el contexto de 1.000, la semilla 101 y la receta de aprendizaje. La ejecución local usa BF16, bloques compilados y una entropía cruzada con reducciones FP32 comprobada contra PyTorch.

El [JSON final original](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) da 0,935106 en castellano, 1,035840 en catalán, 1,090915 en gallego y 1,196413 en euskera. Para alcanzar 1,0350 modificando solo el castellano haría falta mejorar unos 0,00919 puntos. Si solo mejorase una de las otras tres lenguas, harían falta unos 0,01838.

Compartimos las primeras 250.000 filas y guardamos el estado completo justo después del paso 10.000. Cada rama continúa con las filas restantes y solo activa su cambio a partir del 10.001. Las exportaciones al 10, 25 y 50 % deben ser idénticas. Los dos últimos cortes miden el efecto de los cambios. **Este diseño responde a si funciona introducirlos a mitad de camino.** Su efecto desde el primer paso requiere otra prueba.

## 1 · Ponderación tardía por lengua

El [corpus oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) contiene 70 % ES y 10 % de CA, GL y EU. La evaluación da 40 % a ES y 20 % a cada otra lengua. En los 5.000 grupos **alineados** de 100 filas del primer Parquet comprobamos la distribución 70/10/10/10. Con lotes de 25, el número de filas de castellano varía de 9 a 24 y algunas lenguas pueden faltar.

[Método de Brétema](https://github.com/cervanteslabs/parametro-golfo/blob/c24562a64c5444b4e19c710d94b72d32a23df60c/bretema/train.py) adaptado a una bifurcación al 50 %. Para cada lengua ℓ calculamos

```text
bruto(ℓ) = (cuota_evaluación(ℓ) / cuota_entrenamiento(ℓ)) ^ α
peso(ℓ)  = bruto(ℓ) / suma_j(cuota_entrenamiento(j) × bruto(j))
```

El exponente queda a cero hasta el 50 %, sube linealmente a 0,5 al 75 % y se mantiene hasta el final. El control pesa todas las filas por igual. Brétema hace la subida durante el primer 60 % del recorrido. La división por la suma global mantiene el peso medio esperado en uno. Renormalizar en cada lote alteraría el peso de las filas según las lenguas vecinas.

| Exponente | Peso ES | Peso por cada otra lengua | Cuota efectiva de ES | Cuota efectiva de CA, GL o EU |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 70,0 % | 10,0 % |
| 0,5 | 0,792865 | 1,483315 | 55,5 % | 14,8 % |
| 1, solo referencia | 0,571429 | 2 | 40,0 % | 20,0 % |

La cuota efectiva describe el multiplicador medio de la pérdida, sin prometer que el gradiente de una lengua tenga exactamente esa magnitud. La variante usa `lang` al calcular la pérdida y conserva cada texto en su lugar. La etiqueta nunca entra al modelo durante la inferencia.

**Cómo interpretar el resultado.** Si ES sube 0,002 BPB, las tres demás deben sumar más de 0,004 de reducción para ganar en el agregado. El desglose de las cuatro lenguas mostrará el coste del intercambio. La pérdida de entrenamiento ponderada puede subir solo por el cambio de pesos, de modo que guardamos también la pérdida sin ponderar. El antecedente de Brétema combina varios cambios y deja pendiente aislar este efecto.

## 2 · Copia causal al repetir cinco tokens

Cauce usa un puntero que distribuye masa sobre posiciones del mismo documento y una puerta que mezcla la copia con la generación. Siguiendo la idea de [Pointer Sentinel](https://arxiv.org/abs/1609.07843) y los [modelos generativos con copia](https://arxiv.org/abs/1704.04368), una aparición repetida puede recibir probabilidad por las dos vías.

Fijamos una regla antes del examen. En la posición t buscamos una posición j ≤ t cuyos cinco tokens previos coincidan con los últimos cinco leídos hasta t. Si coinciden, duplicamos la masa que el puntero daba a j. Cada token candidato ya se ha visto en el prefijo. Se permiten coincidencias solapadas y se bloquean las que cruzan el final de documento. El token objetivo se usa únicamente al calcular la pérdida.

Sean p la probabilidad de copiar, c la distribución del puntero, h la suma de c en las posiciones coincidentes y M la máscara binaria de coincidencia. El refuerzo correcto para la **mezcla completa** es

```text
c' = c × (1 + M) / (1 + h)
p' = p × (1 + h) / (1 + p × h)
```

Cuando no hay coincidencias h = 0 y se recupera el control. En el [modelo local](modeling_cauce.py) sumamos `log(1+h)` al logit de la puerta. La distribución y la pérdida deben seguir coincidiendo. Brétema utiliza una [tercera distribución](https://github.com/cervanteslabs/parametro-golfo/blob/c24562a64c5444b4e19c710d94b72d32a23df60c/bretema/modeling_bretema.py) con su propia puerta. Nuestro cambio conserva el número de parámetros y reutiliza el puntero aprendido.

### Evidencia previa en filas de entrenamiento

La prueba exploratoria se hizo en CPU, en FP32, con pesos publicados del 75 %. El modelo había visto las primeras 375.000 filas. Se exploraron longitudes de uno a seis y varios multiplicadores en las 128 filas siguientes. Se congeló la combinación de cinco tokens y factor dos antes de comprobar otras 384 filas. Ambos tramos proceden exclusivamente del corpus de entrenamiento.

| Tramo en índices desde cero, fin excluido | Predicciones | Coincidencias | Δ bits por 1.000 predicciones | IC 95 % por filas | Filas mejor / peor / empate |
|---|---:|---:|---:|---:|---:|
| Exploración [375000, 375128) | 128.000 | 3.292 | −0,51948 | [−0,98390, −0,13789] | 57 / 67 / 4 |
| Comprobación [375128, 375512) | 384.000 | 12.654 | −0,49617 | [−0,78738, −0,24855] | 170 / 205 / 9 |

En el segundo tramo hay coincidencias en el 3,30 % de las posiciones. La pérdida media disminuye aproximadamente un 0,0117 %, aunque más filas empeoran que mejoran. El desglose de Δ bits por 1.000 predicciones da −0,5135 en ES, −0,3646 en CA, −0,9439 en GL y −0,0949 en EU. La pequeña muestra y las diferencias entre fuentes aconsejan medir directamente el BPB. El informe original y las filas por separado quedan en `resultados/sondeo-cauce/`. No extrapolamos estos bits por token al examen.

### Dos preguntas distintas

1. **Efecto inmediato.** Evaluar dos veces los mismos pesos publicados al 75 % y 100 %, con y sin el refuerzo. Mantener el mismo evaluador, precisión, lote y prefijo. Comparar por documento.
2. **Efecto después de entrenar.** Comparar `idiomas-copia` con `idiomas`. La puerta y el puntero pueden compensar parte de la nueva regla. Con una continuación adicional `copia` frente a `control` se mide el efecto sin ponderación lingüística. Las cuatro ramas juntas permiten calcular la interacción como `(idiomas-copia − idiomas) − (copia − control)`.

**Riesgo.** Una plantilla repetida puede introducir una fecha o importe diferente cada vez. Si el puntero ya asignaba suficiente masa a la coincidencia, reforzarlo puede perjudicar esas continuaciones. Por eso se comparan las cuatro lenguas, los estratos por fuente y el número de documentos que mejoran. El examen nunca interviene en la selección de longitud o multiplicador.

## 3 · Cambiar cómo aprende el tronco

Grok propuso dos intervenciones que conviene separar. La primera actúa en el optimizador. La segunda cambia el recorrido de los valores dentro de la atención. Cada una tiene su propia continuación desde el mismo estado.

### 3.1 · Segundo momento por fila inspirado en NorMuon

La receta ya usa [Muon](https://github.com/KellerJordan/Muon) para las matrices de los bloques y AdamW para el resto. Muon acumula momento y ejecuta cinco iteraciones de Newton–Schulz. En matrices rectangulares restituimos la orientación original antes de normalizar las filas. A partir del paso 10.001, para cada matriz de actualización U, calculamos la media de cuadrados por fila y una media móvil con β₂ = 0,95.

```text
v_i = 0,95 × v_i + 0,05 × media_j(U_ij²)
R_ij = U_ij / raíz(v_i + 10⁻¹²)
U' = R × norma_F(U) / máx(norma_F(R), 10⁻¹²)
```

El momento nuevo empieza en cero. Conservamos el momento anterior de Muon, el calendario y la escala de la actualización original por matriz. La norma de Frobenius mide el tamaño total de los componentes. Preservarla ayuda a aislar cómo se distribuye el paso entre filas. El [artículo de NorMuon](https://arxiv.org/abs/2510.05491) y su [implementación](https://github.com/zichongli5/NorMuon) motivan el segundo momento. La escala que elegimos es una adaptación a la receta de Cauce.

**Ventaja.** No cambia los pesos necesarios para inferencia. El coste añadido se concentra en las actualizaciones de matrices.

**Riesgo.** Las filas con momento pequeño se pueden amplificar. Los primeros pasos tras la bifurcación son especialmente informativos. Revisaremos gradientes no finitos, continuidad de la pérdida y estabilidad de la trayectoria. El [NorMuon V4 del ranking](https://github.com/cervanteslabs/parametro-golfo/pull/67) también cambia grupos QK, lote y calendario sobre otro modelo. Su mejora no se puede atribuir a esta modificación aislada.

### 3.2 · Mezcla de valores de la primera atención

[Value Residual Learning](https://aclanthology.org/2025.acl-long.1375/) conecta los valores de la primera atención con capas posteriores. Grok planteó dos coeficientes por capa. Para reutilizar exactamente el prefijo y evitar parámetros nuevos, en la variante `valores` fijamos una mezcla suave, `V usado = 7/8 × V local + 1/8 × V de la primera capa`. Es una elección experimental previa a la evaluación, sin ajuste con el examen.

Las consultas y claves de cada capa se calculan como antes. La atención aplica sus propios pesos a la mezcla. XSA conserva el valor local para eliminar la componente paralela. La conexión que Cauce ya tiene desde la representación inicial hasta cada bloque tampoco cambia.

**Ventaja.** Permite que una capa profunda recupere información léxica de la primera atención sin volver a estimar la distribución de posiciones. **Riesgo.** La mezcla puede favorecer en exceso la información local o competir con la ruta residual y la copia que Cauce ya tiene. Se conserva el gradiente a través de la primera capa.

## Lectura y límites

- La comparación principal usa el último corte de cada continuación y el control local. El corte del 75 % sirve para estudiar la trayectoria.
- Para cada par se calculan diferencias por documento y 10.000 réplicas de bootstrap pareado por lengua y fuente. Las réplicas preservan los pesos 0,4/0,2/0,2/0,2. Un intervalo que cruza cero deja el signo incierto bajo ese remuestreo.
- El bootstrap mide la variabilidad entre documentos. La variabilidad al reinicializar un modelo exige nuevas semillas. Con varias comparaciones, los intervalos individuales son descriptivos. Una victoria pequeña con una semilla merece repetición antes de calificarla de robusta.
- El objetivo de 1,0350 y la marca del líder se informan por separado. Quedan fuera cualquier modificación del orden de filas, el reentrenamiento sobre el examen y la elección de coeficientes mediante el examen.
- La propuesta original de Grok priorizaba el diagnóstico de copia congelada, seguido del peso por idioma y los cambios de tronco por separado. El plan aprobado incluye un control local, ponderación, ponderación con copia y optimizador. Las variantes aisladas de copia y de valores están disponibles para completar el análisis.
