# Minigolfo en la GB10 · Las diez mejores recetas

Investigación de **Grok 4.7**, revisada y ampliada con los resultados de los cinco cortes por Codex. Instantánea del [29 de diciembre de 2026 a las 17:55 UTC](https://github.com/cervanteslabs/parametro-golfo/blob/2cccc45ba23cb4e25c5417986c746a3dc6fe6f10/leaderboard/LEADERBOARD.md). La clasificación cuenta nueve participantes y ofrece otra tabla con todos los envíos. Aquí se estudian los diez mejores **envíos**. Al final se cubren también los otros cuatro participantes.

## Qué aprovecharía

**Mantendría Cauce Léxico como control y ensayaría primero el peso por lengua.** Los siete primeros usan copia causal, es decir, pueden recuperar tokens que ya han visto en el documento. Cinco de esos siete son de un mismo autor y varias recetas comparten código. Ese patrón justifica estudiar la copia en un control fuerte, aunque aporta menos evidencia de la que sugerirían siete experimentos independientes.

La otra pista es **cuándo** comparar. Cauce Libre ocupa el quinto lugar de estos diez a mitad del recorrido. En el último cuarto recorta 0,0782 BPB y termina segundo. Brétema va segundo a mitad del recorrido y termina tercero. Para evaluar el efecto de una modificación tardía necesitamos terminar el calendario.

## Los cinco cortes

Cada número se ha recalculado desde un JSON mediante el [validador oficial](../../evals/bpb_heldout/tools/bpb_ponderado.py). Se han comprobado las cuatro tareas v1.2, los 600 documentos, el prefijo EOS 1 y la ausencia de límite. El BPB ponderado suma 40 % de castellano y 20 % de cada una de las otras tres lenguas. **Menor es mejor.** La última columna determina la clasificación. El 50 % equivale a unos 250 M de tokens, con pequeñas diferencias según la receta.

**Los diez envíos figuran sin verificar** en [la tabla de referencia](../../leaderboard/LEADERBOARD.md). Comprobar los JSON valida las cuentas. El equipo del proyecto exige además reproducir el resultado con los pesos para otorgar la marca de verificación. El GPT-98M de referencia queda fuera.

| # | Envío y PR | Autor | 10 % | 25 % | 50 % | 75 % | 100 % |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | [Cauce Léxico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | EduardGilM | 1,2555 | 1,1695 | 1,1255 | 1,0866 | **1,0387** |
| 2 | [Cauce Libre](https://github.com/cervanteslabs/parametro-golfo/pull/44) | EduardGilM | 1,3438 | 1,2463 | 1,1930 | 1,1243 | **1,0461** |
| 3 | [Brétema](https://github.com/cervanteslabs/parametro-golfo/pull/75) | rubenfb23 | 1,2989 | 1,1933 | 1,1397 | 1,1013 | **1,0610** |
| 4 | [Cauce Pares](https://github.com/cervanteslabs/parametro-golfo/pull/47) | EduardGilM | 1,3546 | 1,2607 | 1,2096 | 1,1420 | **1,0626** |
| 5 | [Loop 74M K2 Copy](https://github.com/cervanteslabs/parametro-golfo/pull/72) | hsilvosa | 1,3028 | 1,2109 | 1,1632 | 1,1202 | **1,0677** |
| 6 | [H-Net](https://github.com/cervanteslabs/parametro-golfo/pull/36) | EduardGilM | 1,3778 | 1,2471 | 1,1815 | 1,1208 | **1,0698** |
| 7 | [Cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37) | EduardGilM | 1,3926 | 1,2642 | 1,1983 | 1,1356 | **1,0765** |
| 8 | [NorMuon V4](https://github.com/cervanteslabs/parametro-golfo/pull/67) | maarcoscuesta18 | 1,4392 | 1,2894 | 1,2148 | 1,1480 | **1,0830** |
| 9 | [DoryNeon](https://github.com/cervanteslabs/parametro-golfo/pull/59) | EduardGilM | 1,5364 | 1,3120 | 1,2090 | 1,1496 | **1,0902** |
| 10 | [Qwen3 Muon 5080](https://github.com/cervanteslabs/parametro-golfo/pull/69) | jsancs | 1,4501 | 1,2996 | 1,2245 | 1,1594 | **1,0955** |

[Cauce Expertos](https://github.com/cervanteslabs/parametro-golfo/pull/52) declara 1,0376. Lo trato como referencia externa. La [receta de la rama](https://github.com/cervanteslabs/parametro-golfo/blob/849233bedea3aa7f9728820149f25a3afe9f731b/cauce/README.md) sí contiene un [enlace al JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/results_ck_100.json), pero devolvió HTTP 404 en esta revisión. La propuesta queda fuera de esta instantánea.

## Cómo leer las arquitecturas

Un Transformer causal elige el próximo token usando solo lo leído. La **atención** decide a qué posiciones mirar. El **MLP** transforma la representación de cada posición. Una **puerta** aprende cuánto debe contribuir una señal. Un **puntero de copia** suma probabilidades de apariciones anteriores de un mismo token. Por ejemplo, si un apellido se repite en un boletín, puede asignarle probabilidad directamente aunque sea poco frecuente en todo el corpus.

Otras decisiones afectan al entrenamiento. **Muon** ajusta las matrices a partir de una aproximación a su dirección ortogonalizada. **AdamW** adapta el paso de cada componente y se usa a menudo para tablas y escalas. **EMA** suaviza la variación de pesos promediando pasos recientes. Con un **bucle**, un bloque usa sus parámetros varias veces. Con **expertos**, cada token utiliza solo parte de los parámetros. Ambas diferencias importan al calcular los FLOPs.

Las cifras de memoria y tiempo siguientes corresponden al equipo declarado por cada autor. En una GB10 la memoria se comparte con la CPU y con los demás procesos. Un pico de 9 GiB en cada una de cuatro GPU no garantiza el mismo pico al concentrar el trabajo en una GPU.

### 1 · Cauce Léxico

**Cómo funciona.** El Transformer tiene 12 capas de ancho 768, 12 cabezas, MLP ReLU² de 2.176 y un puntero de 64. La entrada combina el token actual con el anterior. Un hash selecciona un vector en una tabla de 65.536 × 64 para representar el par. En la salida una puerta mezcla vocabulario y copia. Multiplicar por 1,65 la puntuación del puntero antes del softmax concentra la probabilidad en los candidatos mejor puntuados. El puntero y la memoria local respetan los finales de documento.

**Receta.** 97.989.712 parámetros, 20.000 pasos de 25 filas, Muon a 0,010 y AdamW por grupos. Calienta 30 pasos y exporta EMA. El autor declara 2,969 × 10¹⁷ FLOPs, 1.102 s y 15,15 GiB de pico en H200. [Modelo y receta](https://github.com/cervanteslabs/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce) · [JSON final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json).

**A favor.** Lidera en los cinco cortes y en cada lengua al final. Tiene una vía explícita para recuperar nombres y frases locales. Es el control de la GB10.

**En contra.** La diferencia de 0,00743 BPB frente a Libre mezcla memoria de pares, concentración de la copia, ancho del MLP, lote y EMA. La tabla solo recoge la semilla 101. Queda cerca de un 1,04 % de margen de cómputo según su recuento.

### 2 · Cauce Libre

**Cómo funciona.** Mantiene los 12 bloques de ancho 768 y el MLP de 2.432 de Cauce. Separa la tabla de entrada y la proyección de salida. Cada canal aprende cuánto incorporar del token anterior. La atención XSA elimina la componente paralela al valor actual y una puerta regula cada cabeza. La idea es reducir la información redundante que vuelve a la misma posición.

**Receta.** 98.464.080 parámetros, 10.000 pasos de 50 filas, Muon a 0,014 y AdamW. Declara 2,989 × 10¹⁷ FLOPs y 28,85 GiB de pico en H200. [Código](https://github.com/cervanteslabs/parametro-golfo/tree/2bc06e2b3f5460c628b4a6c91e9e1dbe71f39c10/cauce) · [repeticiones](https://github.com/cervanteslabs/parametro-golfo/pull/44) · [JSON final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json).

**A favor.** La media de tres semillas es 1,04626 con desviación muestral de 0,00014. Sirve de ejemplo de por qué merece la pena esperar al descenso final del paso de aprendizaje.

**En contra.** Su ejecución publicada usó casi el doble de memoria que Léxico. El cambio conjunto de arquitectura y lote impide aislar XSA. Léxico ya conserva sus ideas principales.

### 3 · Brétema

**Cómo funciona.** Un Transformer de 12 × 768 con MLP de 2.048 enlaza capas simétricas y recuerda secuencias de dos a cuatro tokens mediante tablas hash. Una puerta elige entre generar, copiar y **continuar una frase repetida**. Si la historia reciente coincide con una secuencia anterior de uno, dos, tres o cuatro tokens, esa continuación recibe un peso relativo de 1, 8, 64 o 512.

**Receta.** 95.371.953 parámetros, 12.500 pasos de 40 filas. Muon a 0,012 con cuatro iteraciones, AdamW y EMA. El exponente de ponderación de lenguas sube a 0,5 durante el primer 60 % del recorrido. Publica 2,861 × 10¹⁷ FLOPs por 6ND, 5,09 horas de GPU y 9,39 GiB de pico con cuatro RTX 3090. [Código](https://github.com/cervanteslabs/parametro-golfo/tree/c24562a64c5444b4e19c710d94b72d32a23df60c/bretema) · [envío completo](https://github.com/cervanteslabs/parametro-golfo/tree/b87f6c18c43e6143b24dd4e5ea7f3365bb79419a/leaderboard/envios/2026-S53/bretema).

**A favor.** Ofrece dos ideas separables en nuestra GB10. Ponderar por lengua conserva los datos y el orden. Reforzar una continuación reconocible puede aprovechar el puntero de Léxico.

**En contra.** Su resultado mezcla las dos ideas y otros cambios. Nuestra ponderación empieza más tarde y nuestra copia refuerza el puntero existente. Reproducir Brétema entero exigiría partir de cero.

### 4 · Cauce Pares

**Cómo funciona.** Tres bloques procesan la secuencia completa. Diez bloques interiores agrupan dos estados por posición y trabajan con longitud 500. Otros tres bloques y el puntero vuelven a 1.000 posiciones. Para preservar la causalidad, la pareja que alimenta la salida de la posición 2j termina en 2j. Aquí se comprime la secuencia. En Léxico, el par solo sirve para consultar la tabla de entrada.

**Receta.** Parte de Libre con MLP de 2.752 y aplica Muon también a las proyecciones de los pares. Tiene 133.070.784 parámetros físicos. El autor estima 98.954.676 por posición contando la tabla de entrada completa, 2,985 × 10¹⁷ FLOPs y 28,75 GiB de pico en H200. [Modelo y contabilidad](https://github.com/cervanteslabs/parametro-golfo/tree/a208db103d5d9b63c2ca558ea0ac50af502681c4/cauce) · [JSON final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-pares-s101/results_ck_100.json).

**A favor.** La frecuencia fija permite dedicar más capacidad a las capas centrales con formas de tensor predecibles y sin un selector aprendido.

**En contra.** Pierde 0,01655 BPB frente a Libre y empeora en todas las lenguas. El emparejamiento rígido puede juntar fragmentos poco relacionados. Probarlo en la GB10 exigiría otro entrenamiento completo.

### 5 · Loop 74M K2 Copy

**Cómo funciona.** Dos bloques de entrada, cuatro centrales que se recorren dos veces y dos finales. Son ocho bloques físicos y doce ejecuciones. La atención agrupa 12 cabezas de consulta en seis grupos que comparten claves y valores. Añade puertas, XSA, mezcla con el token anterior, una tabla de pares de 65.536 × 64 y un puntero causal de dimensión 128. Usa MLP SwiGLU de 2.048 y ancho 768.

**Receta.** 73.662.722 parámetros únicos y 97.786.626 contados con repeticiones. Muon a 0,012, AdamW, EMA y 19.968 pasos de 25 filas. Procesa 499,2 M de tokens. El autor estima 2,929 × 10¹⁷ FLOPs por 6ND y aproximadamente 2,930 × 10¹⁷ con la atención adicional del puntero. Declara 23,71 GB de pico en H200. [Código](https://github.com/hsilvosa/loop/commit/b22e64ff398cc5ff1051726731dff6e7725a37ac) · [envío completo](https://github.com/cervanteslabs/parametro-golfo/tree/196c08efa853356a2ed8e43e0e86078f2e2ef9e6/leaderboard/envios/2026-S53/loop-74m-k2-copy).

**A favor.** Reutilizar pesos reduce el tamaño del modelo guardado y del estado del optimizador. Merece atención si la memoria limita la ejecución.

**En contra.** Las capas centrales se ejecutan dos veces y las activaciones intermedias también consumen memoria. Con tantas modificaciones falta un control idéntico sin puntero. El bucle cambia la estructura de nuestro prefijo.

### 6 · H-Net

**Cómo funciona.** Cuatro bloques iniciales y cuatro finales de ancho 640 rodean diez bloques de ancho 768. El selector conserva diez de cada veinte posiciones a partir de la semejanza con el estado anterior y una estimación de dificultad. El interior procesa 500 posiciones. Una media móvil causal vuelve a expandir los estados. También hay tabla de pares y copia. El selector decide con el prefijo disponible y actualiza su umbral al terminar cada paso.

**Receta.** 151.880.776 parámetros entrenables y una media de 87.996.428 aplicados por posición según el autor. 3.906 pasos de 128 filas con Muon y AdamW, 2,928 × 10¹⁷ FLOPs y 16,98 GiB en A100. [Implementación](https://github.com/cervanteslabs/parametro-golfo/tree/f79f6328a4e6722a7000045dcd657290d85a9522/hnet) · [H-Net original](https://github.com/goombalab/hnet) · [JSON final](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_100.json).

**A favor.** La compresión adaptativa intenta concentrar el cálculo donde cambia el contenido. A tres cuartos de recorrido todavía aventaja a Libre.

**En contra.** Hay que auditar la selección, las cuotas y la expansión para descartar información futura. Su ventaja intermedia desaparece al final. Para la GB10 habría que medir el coste de reunir y dispersar estados.

### 7 · Cauce original

**Cómo funciona.** Doce bloques de ancho 768 con atención causal, posiciones rotatorias y MLP ReLU² de 2.432. Entrada y salida comparten tabla. El puntero de 64 busca apariciones previas dentro del documento. La clave combina el estado de cada candidato y el de su predecesor. Cada capa puede recuperar parte de la entrada inicial.

**Receta.** 86.468.496 parámetros, 5.000 pasos de 100 filas en dos microlotes, Muon a 0,014 y AdamW. Declara 2,940 × 10¹⁷ FLOPs y 27,18 GiB de pico en H200. [Código](https://github.com/cervanteslabs/parametro-golfo/tree/3da489b1836d6a141328f63d3aec79bf53a3ee0d/cauce) · [tres semillas](https://github.com/cervanteslabs/parametro-golfo/pull/37) · [JSON final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json).

**A favor.** Es la versión más sencilla para estudiar la mezcla de generación y copia. La media publicada de tres semillas es 1,0737 y la desviación muestral 0,0024.

**En contra.** La diferencia frente al GPT de referencia incluye el optimizador y la arquitectura. La dispersión también ilustra el riesgo de interpretar mejoras diminutas de una sola semilla. Una vuelta a esta receta en la GB10 perdería los avances conjuntos de Libre y Léxico.

### 8 · NorMuon V4

**Cómo funciona.** Mantiene el GPT de referencia de 12 capas, ancho 768, 12 cabezas y MLP GELU de 3.072. Cambia la forma de actualizar sus matrices. Procesa consultas y claves en grupos de seis cabezas y modula la actualización con la raíz cuarta del segundo momento. La expansión del MLP usa estadísticas por columnas y el resto por filas. Limita la norma de cada actualización en relación con el peso.

**Receta.** 97.638.912 parámetros, 7.812 pasos de 64 filas, tasa máxima 0,0012 y calendarios separados para las matrices y AdamW. Declara 2,929 × 10¹⁷ FLOPs por 6ND, 2,79 horas de GPU y 10,35 GiB de pico en cuatro RTX 3090. [Código](https://github.com/maarcoscuesta18/parametro-golfo/commit/eb6935be2211b529afbb9890bc0ff057faf68a2d) · [envío completo](https://github.com/cervanteslabs/parametro-golfo/tree/df0df588e4cbabb31d1753ece111869981314e4d/leaderboard/envios/2026-S53/normuon-v4-s101).

**A favor.** Conserva la arquitectura y permite evaluar con el mismo formato de modelo. Es la vía que menos modifica la inferencia.

**En contra.** También cambian el lote y el calendario. En nuestra rama probamos una adaptación más acotada de NorMuon con un segundo momento por fila y conservación de la norma de cada matriz. El resultado de V4 no predice la ganancia después de 250 M de tokens de Muon.

### 9 · DoryNeon

**Cómo funciona.** Combina un núcleo recurrente de diez subcapas entre dos tramos de ocho, ancho 640, atención local de ventana 256 y atención global. Cinco módulos eligen dos de ocho expertos por token y añaden uno compartido. La lectura residual aprende a recuperar información de distintos tramos. A partir del 60 % del cómputo, el núcleo puede recorrer varias profundidades, hasta cuatro vueltas.

**Receta.** 118.845.152 parámetros físicos, 86.883.812 activos de media, 3.906 pasos de 128 filas, Muon y AdamW. Publica 2,990 × 10¹⁷ FLOPs y 39,83 GiB de pico en H200. [Implementación y controles](https://github.com/cervanteslabs/parametro-golfo/tree/43938959e3308d85f6d38bb0abd25ef5c30f1f95/parametrominigolfo) · [envío en borrador](https://github.com/cervanteslabs/parametro-golfo/tree/d70ede7a2e2fd9a9a8c24b4c651975b4f7d2b9c9/leaderboard/envios/2026-S53/doryneon) · [pesos en GitHub](https://github.com/EduardGilM/parametro-golfo/releases/tag/doryneon-minigolfo-s101).

**A favor.** Publica una comparación especialmente útil con los mismos pesos. En BF16, cuatro vueltas frente a una cambian el BPB en −0,00006, con intervalo del 95 % de −0,00013 a +0,00002. La versión de una vuelta reduce el tiempo de procesar contexto según el autor.

**En contra.** El intervalo incluye cero. Aumentar profundidad en inferencia aporta una ventaja incierta y exige más tiempo. El corte del 50 % usa una vuelta y el final cuatro. En la GB10 también habría que validar la implementación de atención lineal y dejar margen para sus activaciones.

### 10 · Qwen3 Muon 5080

**Cómo funciona.** Qwen3 denso inicializado desde cero. Quince capas de ancho 640, MLP SwiGLU de 1.792 y diez cabezas de consulta que comparten dos conjuntos de claves y valores. Normaliza consultas y claves de atención. Entrena las matrices internas con Muon y deja las tablas y escalas a AdamW.

**Receta.** 76.862.720 parámetros, 5.000 pasos de 100 filas, microlotes de diez, 2 % de calentamiento y descenso lineal el último 45 %. Declara 2,933 × 10¹⁷ FLOPs incluyendo atención y Muon, 2,27 horas en una RTX 5080 y 8,96 GiB de pico. [Código](https://github.com/jsancs/parametro-golfo/commit/d0aa2c5e964d0238827bfb77ab98bb7491d5e447) · [envío completo](https://github.com/cervanteslabs/parametro-golfo/tree/060dc50e27c9ad7e3aba23e7b91b70686f28189d/leaderboard/envios/2026-S53/qwen3-muon-5080).

**A favor.** Se ha entrenado en una sola GPU de consumo, con poco uso de memoria y exportación estándar. Es una alternativa práctica si prima la portabilidad.

**En contra.** Queda a 0,05681 BPB del líder. Pasar de Léxico a Qwen3 cambia la forma de las matrices y elimina el puntero. Requeriría un entrenamiento nuevo y no aislaría el efecto de Muon.

## Los otros cuatro participantes de la clasificación histórica

Los cinco primeros participantes ya aparecen en las fichas anteriores. Estas son las propuestas restantes, con sus puestos **por persona** y los enlaces a sus configuraciones originales.

| Puesto | Autor y propuesta | BPB | Qué ensaya | Ventaja y riesgo en la GB10 |
|---:|---|---:|---|---|
| 6 | fj-blanco · [Batán](https://github.com/cervanteslabs/parametro-golfo/blob/159f199417c4edf082f722c7a671a11f0c63b9b8/leaderboard/envios/2026-S53/batan-98m/envio.json) | 1,0976 | Frecuencias y 32 transiciones por fila como referencia del vocabulario y de seis cabezas | Estadística causal explícita. El recuento declarado excluye atención común y el propio autor calcula que al sumarla rebasaría el tope. Conviene aclarar el criterio antes de adaptarlo. |
| 7 | gomjota · [Qwen3 MuonEq-R](https://github.com/cervanteslabs/parametro-golfo/blob/e45f88a04f6622a94d9d57306a50b356e7891b45/leaderboard/envios/2026-S53/qwen3-muon-eq-r/envio.json) | 1,0989 | Qwen3 de 12 × 768 y normalización por filas *antes* de ortogonalizar | Exportación estándar y dos semillas. Las modificaciones del modelo y el optimizador van juntas. Sirve de comparación conceptual con la normalización posterior de nuestra rama. |
| 8 | maurovidal23 · [SOAP, PR 74](https://github.com/cervanteslabs/parametro-golfo/tree/02210d3352a8d9d137872cbc90fafc08c767192c/experimentos/exp02_optimizadores/s101_soap) | 1,1027 | GPT-98M con SOAP, precondicionamiento cada diez pasos y calendario coseno | Prueba el optimizador en una L4. Hay que medir la memoria de sus matrices auxiliares y contabilizar su trabajo adicional. |
| 9 | AlejandroDopico2 · [Loop 69M K2](https://github.com/cervanteslabs/parametro-golfo/blob/d8635d87d654c0919e75f48e5cac1a13d1c1149f/leaderboard/envios/2026-S53/loop-69m-k2-muon/envio.json) | 1,1142 | Ocho bloques físicos y doce ejecutados, SwiGLU, QK-Norm y Muon de PyTorch | Ahorra parámetros físicos. Compararlo con Loop 74M no permite atribuir todo el salto a la copia, porque cambian varias piezas. |

## Decisiones para la GB10

| Acción | Desde qué estado | Qué se puede concluir |
|---|---|---|
| Aumentar la masa de copia tras cinco tokens coincidentes | Pesos publicados al 75 % y 100 %, congelados | Efecto inmediato de cambiar la distribución en inferencia. |
| Continuar el control y probar ponderación por lengua | Estado completo de nuestro paso 10.000 | Efecto de la ponderación tardía bajo una semilla y el mismo orden de datos. |
| Añadir el refuerzo de copia a la ponderación | El mismo paso 10.000 | Comparar con la rama de idiomas mide el efecto adicional de la copia en presencia de ponderación. |
| Ajustar filas después de Muon o mezclar valores de atención | El mismo paso 10.000, cada idea en su propia continuación | Cada intervención se compara con el control. En el caso del optimizador se inicializan a cero las estadísticas nuevas. |
| Cambiar a expertos, agrupar posiciones, compartir capas o sustituir el tronco por Qwen3 | Nueva inicialización | Compara una receta completa. No se pueden reutilizar limpiamente las matrices ni el estado de optimización de Léxico. |

Conservar solo el checkpoint de inferencia del 50 % perdería los pesos sin promediar y los momentos del optimizador. El [protocolo local](README.md) guarda todo el estado y documenta qué cambia en cada continuación. El examen se usa para evaluar las configuraciones fijadas.

### Comprobación reproducible

Desde la raíz, con Python estándar, `python3 -m investigacion.gb10.referencias --descargar` obtiene únicamente los JSON que falten. [El script](referencias.py) lee la clasificación del commit fijado, usa las ramas de envío fijadas por SHA o las publicaciones de EduardGilM, comprueba los 50 JSON y conserva debajo de `resultados/gb10/referencias/2cccc45/` las fuentes, las huellas SHA-256 y los resultados por lengua en `top-10.json`. Sin `--descargar` funciona con la caché local.

Los presupuestos son estimaciones de sus autores. Algunas recetas aplican 6ND y otras detallan atención, puntero y optimizador. Las duraciones proceden de distintos equipos y protocolos. Para decidir qué cabe aquí usamos el recuento de operaciones de nuestra adaptación y mediciones propias de la GB10.
