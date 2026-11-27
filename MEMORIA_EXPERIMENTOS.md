# Selección de características, nuevas señales y modelos para similitud textual

## 1. Objetivo y contexto

El proyecto aborda la tarea **Semantic Textual Similarity (STS) de SemEval 2012**. Cada ejemplo contiene dos frases en inglés y una puntuación humana de similitud, `gs`, entre 0 y 5. El objetivo es aprender a predecir esa puntuación a partir de medidas numéricas calculadas sobre las frases.

La entrada de los regresores es una matriz de características: cada fila representa un par de frases y cada columna una medida de ese par. El texto se procesa con spaCy y se utilizan recursos de WordNet. La representación entregada a los regresores no incorpora embeddings de palabras o frases previamente entrenados ni corpus externos adicionales a los recursos permitidos del proyecto.

| Conjunto | Procedencia o tipo de texto | Pares de train | Pares de test |
|---|---|---:|---:|
| MSRpar | Paráfrasis de noticias | 750 | 750 |
| MSRvid | Descripciones de vídeos | 750 | 750 |
| SMTeuroparl | Traducciones de textos parlamentarios | 734 | 459 |
| OnWN | Definiciones de OntoNotes y WordNet | 0 | 750 |
| SMTnews | Pares procedentes de traducciones de noticias | 0 | 399 |
| **Total** | | **2.234** | **3.108** |

La medida principal es **Pearson ALL**: se concatenan todos los pares de test y se calcula una única correlación entre predicciones y anotaciones humanas. No es la media de las correlaciones de los cinco conjuntos ni un porcentaje de aciertos.

La referencia académica del apartado de resultados es 0,7562. El objetivo adicional de los experimentos fue superar 0,8. La configuración seleccionada mediante validación de train alcanzó finalmente **0,822012 en test ALL**.

El desarrollo tuvo tres bloques: reducir la representación original, añadir señales complementarias y comparar regresores y estrategias de especialización por conjunto.

## 2. Reducción de las 148 características originales

### 2.1. Motivación

La representación inicial tenía **148 características**: 101 léxicas, 39 sintácticas y 8 semánticas. Incluía variantes próximas entre sí: palabras frente a lemas, versiones con y sin stopwords, tamaños de n-grama y diferentes agregaciones de pesos.

La finalidad de la reducción era conservar la capacidad predictiva con una representación más compacta. Un número menor de columnas facilita interpretar los resultados y comprobar qué aportan nuevas características, aunque no garantiza por sí solo una mejora de generalización.

Se utilizó **HistGradientBoostingRegressor (HGB)** para guiar esta selección. Era rápido en los experimentos previos, admite relaciones no lineales y maneja valores ausentes. Por tanto, las importancias y el subconjunto resultante deben interpretarse como dependientes de este modelo y de los datos de train.

Se fijaron los parámetros previamente elegidos con train:

```text
learning_rate = 0.03
max_leaf_nodes = 31
min_samples_leaf = 10
l2_regularization = 0
max_iter = 1000
early_stopping = True
validation_fraction = 0.1
n_iter_no_change = 20
random_state = 0
```

### 2.2. Importancia por permutación

Para medir la utilidad de una característica se desordenan sus valores entre las filas de un conjunto de validación, manteniendo las demás columnas y las etiquetas. Se vuelve a predecir con el modelo ya entrenado y se mide cuánto cae Pearson.

Para una característica `j`, la importancia estimada es:

```text
I_j = Pearson original − media de Pearson tras permutar j
```

Una caída grande indica que el modelo dependía de esa señal para predecir sobre esos ejemplos. Una importancia cercana a cero indica que su permutación apenas alteró el resultado de ese modelo. No es una medida causal ni demuestra que la característica sea inútil para cualquier otro modelo: una señal correlacionada puede sustituirla.

Cada característica se permutó **cinco veces**. Se guardaron tanto la importancia media como su variabilidad y la frecuencia con que aparecía entre las seleccionadas en las distintas particiones.

### 2.3. Separación entre ranking y comparación de subconjuntos

Se utilizaron diez particiones externas de train, con barajado y semilla 0. En cada una:

1. Se reservó la partición externa de validación.
2. Dentro del entrenamiento externo se separó un **25 % interno**, estratificado por dataset, para calcular la importancia por permutación.
3. El modelo utilizado para el ranking se ajustó con el resto del entrenamiento interno.
4. Se ordenaron las características por su importancia en ese holdout interno.
5. Para cada tamaño candidato se reentrenó HGB con todo el entrenamiento externo y las características mejor valoradas.
6. Se evaluó ese subconjunto en la validación externa, que no había intervenido en el ranking de esa partición.

El HGB mantiene además su propia parada temprana sobre una fracción de sus datos de ajuste. Ese mecanismo es distinto del holdout que se reservó para calcular las importancias.

### 2.4. Correlación entre características

También se calcularon grupos de características con correlación absoluta de Spearman **mayor o igual que 0,98**, mediante agrupamiento jerárquico de enlace completo. Las columnas de cada grupo se permutaron conjuntamente, usando el mismo reordenamiento de filas para conservar su relación interna.

Esta comprobación permitió estudiar información compartida que una permutación individual puede ocultar. **Los grupos tuvieron una función diagnóstica: el ranking utilizado para seleccionar las características fue el de importancias individuales.** No se descartaron automáticamente todas las columnas de un grupo excepto una.

Una correlación alta tampoco implica equivalencia exacta: dos medidas pueden tener valores muy parecidos cuando están definidas, pero producir NaN en filas diferentes, información que HGB puede utilizar.

### 2.5. Elección del tamaño

Se compararon los tamaños 20, 30, 40, 60, 80, 100, 120 y 148. La regla fue elegir **el menor tamaño cuya media de Pearson estuviera como máximo 0,005 puntos por debajo de la referencia completa**.

| Características | Pearson medio de selección | Diferencia frente a 148 | Dentro de tolerancia |
|---:|---:|---:|---|
| 20 | 0,871378 | −0,008759 | No |
| 30 | 0,873525 | −0,006612 | No |
| **40** | **0,877141** | **−0,002996** | **Sí; elegido** |
| 60 | 0,876545 | −0,003593 | Sí |
| 80 | 0,878476 | −0,001661 | Sí |
| 100 | 0,879376 | −0,000762 | Sí |
| 120 | 0,878165 | −0,001972 | Sí |
| 148 | 0,880138 | 0 | Referencia |

La lista definitiva se construyó con las **40 mayores importancias medias** entre los holdouts internos, conservando después el orden original de las columnas. Así se eliminaron 108 características, una reducción del **72,97 %**.

La curva anterior evalúa el procedimiento de selección, que utiliza una lista distinta en cada partición. No equivale a hacer CV sobre una única lista global ya elegida con todo train. Por eso no debe confundirse el 0,877141 de esta curva con el posterior 0,880817 obtenido al evaluar la lista fija de 40 en la primera ronda de nuevas características.

Tras congelar la lista, HGB obtuvo **0,787181 en test ALL**, frente a **0,781773** con las 148 características y los mismos parámetros de referencia.

## 3. Las 40 características conservadas

El subconjunto contiene **26 léxicas, 10 sintácticas y 4 semánticas**. El sufijo `__nostop` indica que la medida utiliza la vista de la frase sin stopwords. El análisis de spaCy se realiza sobre la frase completa; el filtrado se aplica después, compartiendo el mismo parseo.

### 3.1. Características léxicas: 26

| Identificador exacto | Información representada |
|---|---|
| `jaccard_word_4gram__nostop` | Jaccard de secuencias de cuatro palabras sin stopwords. |
| `jaccard_lemma_4gram__nostop` | Jaccard de secuencias de cuatro lemas sin stopwords. |
| `tfidf_cosine_word_1gram` | Coseno TF-IDF de palabras, conservando stopwords. |
| `tfidf_cosine_word_1gram__nostop` | Coseno TF-IDF de palabras sin stopwords. |
| `weighted_overlap_lemma_1gram__nostop` | Media armónica de coberturas de lemas ponderadas por contenido de información, sin stopwords. |
| `tfidf_cosine_lemma_1gram` | Coseno TF-IDF de lemas, conservando stopwords. |
| `tfidf_cosine_lemma_1gram__nostop` | Coseno TF-IDF de lemas sin stopwords. |
| `gst_char_mm3` | Greedy String Tiling de caracteres, con longitud mínima de coincidencia 3. |
| `gst_char_mm3__nostop` | La misma medida sobre la versión sin stopwords. |
| `char_2gram` | Jaccard de bigramas de caracteres. |
| `char_2gram__nostop` | Jaccard de bigramas de caracteres sin stopwords. |
| `char_5gram__nostop` | Jaccard de secuencias de cinco caracteres sin stopwords. |
| `lcs_char_mean` | Longitud de la subsecuencia común más larga, normalizada por la longitud media. |
| `lcs_char_max__nostop` | Subsecuencia común más larga, sin stopwords y normalizada por la longitud máxima. |
| `lcsubstr_char_mean` | Longitud de la subcadena contigua común más larga, normalizada por la longitud media. |
| `lcsubstr_char_mean__nostop` | La misma medida sobre la versión sin stopwords. |
| `number_log_count` | `log(1 + cantidad de números distintos en s1 + cantidad en s2)`. |
| `number_overlap` | Dice entre los conjuntos de números de ambas frases. |
| `number_subset` | Indicador de que uno de los conjuntos de números está contenido en el otro. |
| `length_mean` | Media del número de palabras de las dos frases. |
| `length_mean__nostop` | Media del número de palabras tras retirar stopwords. |
| `length_ratio` | Longitud de la frase más corta dividida por la más larga. |
| `length_ratio__nostop` | La misma proporción tras retirar stopwords. |
| `jaccard_ne_only` | Jaccard de entidades normalizadas, conservando su tipo. |
| `jaccard_lemmas_plus_ne` | Jaccard de lemas y entidades añadidas como unidades adicionales. |
| `jaccard_lemmas_plus_ne__nostop` | La misma combinación, con la vista de lemas sin stopwords. |

En las medidas de caracteres se comparan palabras en minúsculas unidas por espacios, sin puntuación. La subsecuencia común permite huecos; la subcadena común exige un fragmento contiguo. Greedy String Tiling agrega varios fragmentos coincidentes sin reutilizar sus posiciones.

Hay una diferencia importante entre dos ponderaciones del código: las medidas `tfidf_cosine_*` utilizan IDF, mientras que `weighted_overlap_lemma_1gram__nostop` utiliza por defecto **IC**, calculado a partir de frecuencias de train. No son exactamente la misma ponderación.

### 3.2. Características sintácticas: 10

| Identificador exacto | Información representada |
|---|---|
| `jaccard_dependency` | Jaccard de triples `(lema del padre, dependencia, lema del hijo)`. |
| `role_verb` | Coincidencia exacta de lemas de raíces sintácticas y sus coordinados, como aproximación al predicado. |
| `role_object` | Coincidencia exacta de lemas que ocupan el rol de objeto lógico. |
| `pos_1gram_penn_jaccard` | Jaccard de etiquetas POS Penn Treebank. |
| `pos_2gram_penn_jaccard` | Jaccard de bigramas de etiquetas Penn. |
| `pos_2gram_penn_containment` | Contención simétrica entre bigramas de etiquetas Penn. |
| `pos_4gram_penn_containment__nostop` | Contención de secuencias de cuatro etiquetas Penn sin stopwords. |
| `pos_1gram_upos_jaccard` | Jaccard de etiquetas POS universales. |
| `pos_2gram_upos_jaccard` | Jaccard de bigramas POS universales. |
| `pos_4gram_upos_containment__nostop` | Contención de secuencias de cuatro etiquetas universales sin stopwords. |

La contención implementada toma el máximo entre las dos coberturas direccionales. Permite valorar que la estructura más pequeña esté contenida en la otra. Las medidas de roles originales agregan conjuntos de lemas; no enlazan por separado los argumentos de cada verbo, una limitación que motivó una de las nuevas características.

### 3.3. Características semánticas: 4

| Identificador exacto | Medida WordNet utilizada |
|---|---|
| `wordnet_overlap_path` | Similitud basada en caminos entre synsets. |
| `wordnet_overlap_lch` | Leacock–Chodorow, normalizada. |
| `wordnet_overlap_wup` | Wu–Palmer. |
| `wordnet_overlap_lin` | Lin, con contenido de información del recurso Brown IC de NLTK. |

Estas cuatro características permiten coincidencias parciales entre palabras relacionadas. Trabajan con palabras de contenido y agregan mejores coincidencias entre sentidos. En esta representación original una misma palabra puede ser la mejor coincidencia de varias palabras de la otra frase; no existe una asignación exclusiva uno a uno.

### 3.4. Importancias más altas

| Característica | Caída media de Pearson al permutarla |
|---|---:|
| `tfidf_cosine_lemma_1gram` | 0,14323 |
| `length_mean` | 0,02240 |
| `tfidf_cosine_lemma_1gram__nostop` | 0,01093 |
| `char_2gram` | 0,00878 |
| `number_subset` | 0,00865 |
| `char_2gram__nostop` | 0,00826 |
| `lcsubstr_char_mean` | 0,00813 |
| `wordnet_overlap_path` | 0,00675 |

Son caídas absolutas de correlación sobre los holdouts internos, no porcentajes de aciertos ni coeficientes del regresor. El ranking completo incluye su variabilidad y muestra que las características próximas al corte de 40 son menos estables que las primeras.

## 4. Nuevas características: definición e implementación

Se añadieron cinco características al registro, pasando de 148 a **153 disponibles**. Cuatro se incorporaron a la representación final; la contradicción local se implementó y evaluó, pero se descartó de la lista elegida.

| Símbolo | Identificador | Grupo | En las 44 finales |
|---|---|---|---|
| A | `semantic_alignment_idf` | Semántico | Sí |
| C | `content_coverage_min` | Semántico | Sí |
| N | `contextual_number_overlap` | Léxico | Sí |
| P | `predicate_argument_similarity` | Sintáctico | Sí |
| L | `local_contradiction` | Semántico | No |

Las cinco utilizan vistas del documento completo o un filtrado de contenido explícito; no se generaron variantes adicionales `__nostop`.

### 4.1. A: alineamiento semántico exclusivo y ponderado por IDF

**Motivación.** Las coincidencias exactas pierden paráfrasis con sinónimos. Las medidas WordNet originales permiten reutilizar un mismo token como mejor coincidencia de varios tokens. La nueva característica combina similitud semántica, importancia léxica y emparejamiento exclusivo.

**Unidades.** Se extraen tokens alfabéticos, sin stopwords y con una etiqueta Penn que tenga correspondencia con un POS de WordNet: sustantivos comunes, verbos, adjetivos y adverbios. Se conservan las repeticiones. Los nombres propios NNP/NNPS quedan fuera de esta vista, de forma coherente con las características WordNet anteriores; otras características ya representan entidades.

Cada unidad contiene su lema en minúsculas y su POS de WordNet. La similitud `s(i,j)` es 1 para un par exacto y, para los demás, el máximo de `path_similarity` entre los sentidos compatibles de las dos palabras. Se exige el mismo POS. No se aplica desambiguación Lesk: el máximo entre sentidos puede sobreestimar relaciones cuando una palabra es polisémica.

**Pesos.** Para un lema `w`:

$$
IDF(w)=\log\left(\frac{D+1}{df(w)+1}\right)+1.
$$

`D` es el número de ocurrencias de frases utilizadas para ajustar los pesos y `df(w)` el número de esas frases que contienen el lema. Se utilizan ambas columnas de los pares de entrenamiento; una frase repetida cuenta en cada aparición. El parseo puede deduplicarse para ahorrar cómputo, pero eso no elimina sus repeticiones al ajustar las frecuencias. Los pesos se estiman sobre los lemas de las frases de ajuste; los denominadores siguientes utilizan solo sus palabras de contenido.

**Emparejamiento.** Primero se fijan coincidencias exactas de `(lema, POS)`, respetando multiplicidades. En los tokens restantes se resuelve una asignación uno a uno de peso máximo mediante `linear_sum_assignment`. El peso de una arista es:

$$
W_{ij}=(w_i+w_j)s(i,j),\qquad w_i=IDF(\text{lema}_i).
$$

Cada token participa como máximo en un par. La optimización se realiza sobre los restos: no es un óptimo global que pueda deshacer las coincidencias exactas fijadas previamente.

Si `M` es el conjunto de pares asignados y `W_1`, `W_2` la suma de IDF de **todos** los tokens de contenido de cada frase:

$$
A=\frac{\sum_{(i,j)\in M}(w_i+w_j)s(i,j)}{W_1+W_2}.
$$

Los tokens no emparejados permanecen en los denominadores y aportan cero al numerador. El resultado está entre 0 y 1. Si solo una frase tiene contenido, A vale 0; si ninguna tiene contenido, se devuelve NaN.

Las unidades y los lados del problema se ordenan de forma canónica. Así, intercambiar las frases no cambia el resultado ni los desempates de la asignación.

### 4.2. C: cobertura mínima del contenido

**Motivación.** Una frase puede explicar toda la información básica de otra y añadir detalles importantes. Una única similitud agregada no describe directamente qué lado queda peor cubierto.

C reutiliza **exactamente el alineamiento de A**. No busca un segundo emparejamiento que maximice su propio valor. A partir de `M`, calcula:

$$
C_1=\frac{\sum_{(i,j)\in M}w_i s(i,j)}{W_1},
\qquad
C_2=\frac{\sum_{(i,j)\in M}w_j s(i,j)}{W_2},
\qquad
C=\min(C_1,C_2).
$$

El mínimo conserva la simetría respecto al orden de las frases y representa la cobertura del lado menos explicado por el otro. Incluye las palabras sin correspondencia en los denominadores.

Ejemplo ilustrativo, con pesos uniformes:

```text
A man runs.
A man runs from the police.
```

Si las unidades de contenido son `man, run` y `man, run, police`, las dos coincidencias exactas cubren completamente la primera frase y dos tercios de la segunda. A sería 0,8 y C sería 2/3. Con IDF reales, la penalización depende de la importancia del contenido adicional.

C está entre 0 y 1 y comparte los casos vacíos de A: 0 si solo una frase tiene contenido y NaN si ninguna lo tiene.

**Ajuste y caché de A/C.** En las rondas de nuevas características y búsquedas posteriores, los IDF se ajustaron únicamente con las frases del entrenamiento de cada fold, y se aplicaron a sus filas de entrenamiento y validación. Se cachean las unidades y las similitudes WordNet; la asignación se recalcula porque los pesos pueden cambiar entre folds. Para el ajuste final y test se emplean los pesos de todo train.

### 4.3. N: coincidencia de números asociados a su referente

**Motivación.** Las características numéricas originales comparan conjuntos globales de números. No distinguen qué cantidad corresponde a cada entidad u objeto.

Ejemplo:

```text
Two dogs chase three cats.
Three dogs chase two cats.
```

Ambas frases contienen los números 2 y 3, pero los asignan a referentes diferentes. N extrae un **multiconjunto** de triples:

```text
(cantidad normalizada, lema del referente, unidad normalizada)
```

Para el ejemplo anterior:

```text
T1 = {(2, dog, sin unidad), (3, cat, sin unidad)}
T2 = {(3, dog, sin unidad), (2, cat, sin unidad)}
```

La cantidad se normaliza mediante reglas deterministas: cardinales ingleses soportados, expresiones compuestas, comas, decimales y escalas comunes. Por ejemplo, `two` y `2`, o `5,000` y `5000.0`, se representan del mismo modo. Se normalizan símbolos y nombres de unidades comunes, como `%` y `percent`, o `$` y `dollars`.

El referente se obtiene a partir del análisis de dependencias: cabeza de una relación `nummod`, objeto de `of` para expresiones como `five kilograms of rice`, ancestro nominal o argumento del predicado. En este último caso se prioriza objeto sobre sujeto y existe un fallback al lema del gobernador. Se usa el documento completo para conservar palabras numéricas que también son stopwords.

Si `c_1(t)` y `c_2(t)` cuentan las apariciones de cada triple:

$$
N=\frac{2\sum_t\min(c_1(t),c_2(t))}{\sum_t c_1(t)+\sum_t c_2(t)}.
$$

El uso de un multiconjunto conserva las repeticiones. El resultado es 1 si no hay cantidades en ninguna frase y 0 si solo una tiene cantidades. En el ejemplo de perros y gatos, N vale 0; la medida numérica global anterior daría 1.

**Limitaciones.** Los referentes coinciden por lema exacto, sin WordNet ni correferencia. El diccionario normaliza nombres de unidades, pero no convierte kilogramos en gramos ni unas monedas en otras. La extracción es una heurística sintáctica, no un intérprete completo de fechas, rangos, fracciones o cantidades financieras.

### 4.4. P: similitud semántica de predicados y argumentos

**Motivación.** Compartir palabras o conjuntos globales de sujetos y objetos no garantiza que se conserve quién realiza cada acción. P enlaza los argumentos a cada predicado y admite coincidencias semánticas.

Se extrae una estructura por cada token con POS `VERB`:

```text
(verbo, sujetos lógicos, objetos lógicos)
```

Se conservan las cabezas de los argumentos y sus coordinados, no todos sus subárboles. La pasiva se normaliza: el sujeto pasivo pasa a objeto lógico y el agente introducido por `by` pasa a sujeto lógico. Por ejemplo, `John bought a car` y `A car was bought by John` pueden producir la misma relación lógica.

Los sujetos se heredan de manera conservadora entre verbos coordinados de la misma voz y en ciertos `xcomp` cuyo padre no tiene objetos. No se infieren objetos compartidos, control de objeto complejo ni correferencias. Los nombres propios y pronombres solo coinciden exactamente; las unidades comunes utilizan WordNet con POS compatible.

Para dos colecciones de argumentos `U` y `V`, conservando sus ocurrencias, se calcula una similitud suave exclusiva:

$$
R(U,V)=\frac{2\sum_{(u,v)\in M_R}s(u,v)}{|U|+|V|},
$$

donde `M_R` es una asignación uno a uno de similitud máxima. Aquí no hay IDF. Si ambos roles están vacíos se omite su comparación; si solo uno está vacío su puntuación es cero.

La puntuación entre dos predicados es la media de la similitud de sus verbos y de los roles disponibles:

$$
Q(p_i,p_j)=\operatorname{media}\bigl(s(v_i,v_j),R(S_i,S_j),R(O_i,O_j)\bigr),
$$

excluyendo de la media los roles ausentes en ambas frases. Se realiza después otra asignación uno a uno entre predicados:

$$
P=\frac{2\sum_{(i,j)\in M_P}Q(p_i,p_j)}{n_1+n_2}.
$$

`n_1` y `n_2` son sus números de predicados. P está entre 0 y 1; devuelve NaN si ninguna frase contiene un verbo léxico y 0 si solo una lo contiene.

P puede reducir la similitud cuando se intercambian sujetos y objetos o cuando cambian las asociaciones entre varias acciones. **No penaliza directamente la negación**: esa información corresponde a L.

La versión implementada depende del parser y está restringida a `VERB`: predicados copulativos representados solo mediante `AUX` y un adjetivo o sustantivo quedan fuera. En los datos se produjeron 38 NaN de P en train y 264 en test, tratados por los modelos según su política de valores ausentes.

### 4.5. L: indicio de contradicción local

**Motivación.** Una gran coincidencia léxica puede ocultar que una frase niega una acción o utiliza un predicado opuesto.

L es un indicador binario. Parte de los predicados anteriores y exige correspondencia de sus argumentos:

1. Debe existir al menos un rol conocido.
2. Cada rol presente en alguna de las dos estructuras debe estar presente en ambas.
3. La similitud de **cada** rol disponible debe ser al menos 0,5; no basta con que la media alcance ese valor.

Con ello se evita, por ejemplo, interpretar automáticamente `John bought a car` y `Mary did not buy a car` como la misma acción negada.

Los verbos son elegibles si su similitud equivale a 1 dentro de la tolerancia numérica o si WordNet recoge una relación de antónimos. Primero se comprueba la equivalencia; solo cuando no se consideran equivalentes se consulta la relación de antónimos. Para emparejar los predicados elegibles se usa una asignación distinta de la de P, con afinidad `1 + media de las similitudes de los roles`; los pares no elegibles tienen afinidad cero.

L vale 1 si alguno de los pares asignados con afinidad positiva cumple una de estas condiciones:

- Verbos equivalentes y presencia diferente de negación.
- Verbos antónimos y ambos sin negación.

La negación se detecta mediante dependientes `neg` del verbo o de sus auxiliares directos. No se propaga entre cláusulas. Si no existen pares elegibles, L vale 0. Los antónimos se consultan sobre los sentidos disponibles de WordNet, sin desambiguación contextual.

Ejemplos ilustrativos:

```text
John bought a car. / John did not buy a car. → L = 1
Prices increased. / Prices decreased.       → L = 1
John bought a car. / Mary did not buy a car. → L = 0
```

L es una señal heurística para el regresor, no un sistema completo de inferencia o contradicción. En el corpus solo se activó para **7 de 2.234 pares de train** y **8 de 3.108 pares de test**. Con mínimos de 10 o 30 ejemplos por hoja, HGB no pudo separar esos siete positivos mediante esta columna. Su inclusión no modificó los resultados de la ronda y quedó fuera del subconjunto final.

### 4.6. Selección de las nuevas señales

Primero se probaron las ocho combinaciones posibles de A, C y N sobre las 40 características. Se usaron los mismos diez folds y parámetros HGB fijos. C y N fueron elegidas por validación:

| Adiciones a las 40 | Características | CV de la lista fija | Test ALL |
|---|---:|---:|---:|
| Ninguna | 40 | 0,880817 | 0,787181 |
| A | 41 | 0,881558 | No evaluado en esa comparación |
| C | 41 | 0,882723 | No evaluado en esa comparación |
| N | 41 | 0,881432 | No evaluado en esa comparación |
| A + C | 42 | 0,881335 | No evaluado en esa comparación |
| A + N | 42 | 0,882571 | No evaluado en esa comparación |
| **C + N** | **42** | **0,883731** | **0,791458** |
| A + C + N | 43 | 0,883468 | 0,792766 |

La configuración de 43 obtuvo un test algo mayor, pero la elección de esta etapa se mantuvo en C+N, porque se había hecho con train.

Después se añadieron P y L a la comparación, permitiendo también reincorporar A para comprobar interacciones. Sobre la base de 42 se probaron ocho combinaciones de A/P/L. **A+P** obtuvo la mejor CV, 0,884478, y test ALL 0,796348. Añadir además L dio el mismo resultado.

Por tanto, la lista definitiva tiene **44 características**:

```text
Las 40 de la selección por permutación
+ content_coverage_min
+ contextual_number_overlap
+ semantic_alignment_idf
+ predicate_argument_similarity
```

Su composición por grupos es 27 léxicas, 11 sintácticas y 6 semánticas. El orden exacto y la lista completa están guardados en el manifiesto de la configuración final.

## 5. Modelos de regresión

Los cuatro algoritmos reciben las mismas características numéricas y aprenden a predecir la nota humana. La selección de parámetros utiliza Pearson, aunque la función de pérdida interna del entrenamiento depende del algoritmo.

### 5.1. Ridge

Ridge combina linealmente las características y aplica regularización L2 a sus coeficientes. Su objetivo puede expresarse como:

$$
\min_{b,\beta}\sum_i\left(y_i-b-x_i^T\beta\right)^2+\lambda\|\beta\|_2^2.
$$

La penalización controla coeficientes grandes y ayuda cuando varias características están correlacionadas. El parámetro principal es `alpha`, que representa la intensidad de esa regularización.

En el pipeline del proyecto se imputan los NaN con cero y se aplica `StandardScaler`. Ambos pasos se ajustan dentro del entrenamiento de cada fold. Ridge es una referencia sencilla y rápida, pero solo representa directamente una combinación lineal de las señales disponibles.

### 5.2. Support Vector Regression: SVR

SVR utiliza un kernel RBF para representar relaciones no lineales entre los vectores de características:

$$
K(x,z)=\exp(-\gamma\|x-z\|^2).
$$

El entrenamiento permite una zona de tolerancia `epsilon` alrededor de la predicción; los errores fuera de esa zona se penalizan. Los parámetros principales son:

- `C`: equilibrio entre regularización y penalización de errores.
- `gamma`: alcance de la influencia de los ejemplos en el kernel RBF.
- `epsilon`: anchura de la zona de tolerancia.

Como las distancias del kernel dependen de las escalas, también se utiliza imputación a cero y estandarización dentro de cada fold. SVR puede aprender relaciones no lineales, aunque su rendimiento depende de estos parámetros y de la representación seleccionada.

### 5.3. HistGradientBoostingRegressor: HGB

HGB construye árboles de regresión de forma secuencial. Cada etapa intenta corregir errores de la predicción acumulada. De manera esquemática:

$$
F_M(x)=F_0(x)+\eta\sum_{m=1}^{M}h_m(x).
$$

La implementación agrupa los valores de las características en histogramas para acelerar la búsqueda de divisiones. Puede aprender umbrales e interacciones: por ejemplo, una coincidencia léxica alta puede interpretarse de forma diferente según las longitudes, los números o la similitud de los predicados.

Los parámetros estudiados incluyen tasa de aprendizaje, máximo de hojas, mínimo de ejemplos por hoja, regularización L2 y proporción de características consideradas en cada división. `max_iter` limita las etapas y la parada temprana puede detener el ajuste antes. HGB admite NaN directamente y no necesita el pipeline de escalado utilizado por Ridge y SVR.

La configuración del grid amplio, reutilizada para los modelos por dominio, fue:

```text
learning_rate = 0.03
max_leaf_nodes = 63
min_samples_leaf = 10
l2_regularization = 10
max_features = 0.6
max_iter = 1000
```

Se mantuvo la parada temprana con `validation_fraction=0.1`, `n_iter_no_change=20` y `random_state=0`. `max_features=0.6` significa que se considera una proporción aleatoria del 60 % de las características **en cada división de un nodo**, no una selección fija de columnas para todo el modelo.

### 5.4. LightGBM

LightGBM también implementa gradient boosting de árboles con histogramas. Su crecimiento prioriza hojas con mayor ganancia. Comparte con HGB la capacidad de representar relaciones no lineales y manejar NaN, pero difiere en la implementación y en los mecanismos de crecimiento, muestreo y regularización.

Los parámetros principales explorados fueron:

- `learning_rate` y `n_estimators`: intensidad y número de etapas.
- `num_leaves` y `min_child_samples`: complejidad y tamaño mínimo de las hojas.
- `reg_alpha` y `reg_lambda`: regularización L1 y L2.
- `colsample_bytree`: proporción de columnas muestreadas por árbol.
- `subsample` y `subsample_freq`: muestreo de filas y su frecuencia.

La configuración elegida en el grid amplio fue:

```text
learning_rate = 0.03
n_estimators = 500
num_leaves = 63
min_child_samples = 10
reg_alpha = 0
reg_lambda = 1
colsample_bytree = 0.7
subsample = 0.8
subsample_freq = 1
```

En este caso se fijó una tarea de regresión y se ajustó el número de árboles mediante CV; no se utilizó test para parada temprana. Cada ajuste de LightGBM empleó un hilo para evitar multiplicar su paralelismo interno por el de la búsqueda externa.

### 5.5. Búsqueda de parámetros y resultados globales

Tras búsquedas iniciales de 24 configuraciones HGB y 48 de LightGBM, se preparó una rejilla amplia para los cuatro modelos. Los árboles se exploraron mediante varios bloques de parámetros, evitando cruzar todas las opciones en un único producto cartesiano. Se eliminaron configuraciones duplicadas teniendo en cuenta los valores por defecto.

| Modelo | Configuraciones amplias | Ajustes con 10 folds | Parámetros elegidos destacados |
|---|---:|---:|---|
| Ridge | 13 | 130 | `alpha=3` |
| SVR | 180 | 1.800 | `C=10`, `gamma=0.01`, `epsilon=0.5` |
| HGB | 183 | 1.830 | 63 hojas, L2=10, `max_features=0.6` |
| LightGBM | 340 | 3.400 | 63 hojas, L2=1, muestreo de filas y columnas |
| **Total** | **716** | **7.160** | |

Se utilizaron diez folds de train con barajado y semilla 0. La decisión se basó en la media de Pearson entre folds. Las nuevas A/C se recalcularon con IDF de cada fold; imputación y escalado, cuando correspondían, permanecieron dentro de su pipeline de entrenamiento. Los ganadores se guardaron antes de evaluar test.

| Modelo global con 44 características | Pearson medio CV | Test ALL |
|---|---:|---:|
| Ridge | 0,837092 | 0,759392 |
| SVR | 0,879706 | 0,783688 |
| HGB | 0,888283 | 0,795715 |
| LightGBM | 0,890704 | 0,796263 |

La búsqueda mejoró la validación, pero mantuvo test alrededor de 0,796. El HGB de la ronda anterior daba 0,796348: la ampliación no produjo por sí sola el salto al objetivo de 0,8. Esta comparación utiliza un subconjunto seleccionado con HGB; no demuestra que esas mismas 44 características sean la representación óptima para Ridge o SVR.

## 6. Modelos generales, especialistas y mezclas

### 6.1. Por qué especializar por conjunto

Un dominio engloba procedencia, estilo y tipo de texto. Las descripciones de vídeos, las noticias y las traducciones parlamentarias presentan vocabulario, estructuras y distribuciones de etiquetas diferentes. Se conoce el dataset de cada par por el archivo de entrada; esa procedencia puede utilizarse para elegir el modelo sin conocer su puntuación humana.

Un modelo general aprende con los 2.234 pares. Un especialista aprende únicamente con los ejemplos etiquetados de su grupo. La especialización puede adaptar mejor la relación entre características y notas, pero dispone de menos datos. Por ello se compararon especialistas puros y combinaciones con el general.

### 6.2. Estrategias comparadas

Para HGB y LightGBM se conservaron las 44 características y sus parámetros del grid amplio. Se probaron:

1. **General:** un regresor entrenado con todo el train.
2. **Individual:** tres especialistas, uno por MSRpar, MSRvid y SMTeuroparl.
3. **Agrupada:** un especialista para MSRpar+SMTeuroparl y otro para MSRvid.
4. **Mezclas:** cada una de las dos estrategias especializadas combinada con el modelo general.

La mezcla es:

$$
\hat y=(1-\alpha)\hat y_{general}+\alpha\hat y_{especialista},
\qquad \alpha\in\{0.25,0.5,0.75,1\}.
$$

El caso `alpha=0` se representa una sola vez mediante el modelo general. Hay nueve estrategias por algoritmo y 18 en total. La misma alpha se utiliza en los tres dominios conocidos, evitando ajustar un peso separado para cada uno.

Si un experto tiene menos de 200 filas de entrenamiento en una partición, su ruta utiliza el general. Este límite no se activó con los datos actuales. **OnWN y SMTnews utilizan siempre el general**, porque no tienen etiquetas de entrenamiento; agrupar sus ejemplos de test no crea datos de train.

### 6.3. Validación y selección

Se utilizaron diez folds estratificados por dataset. Cada fila de train recibió exactamente una predicción fuera de muestra, u **OOF**, de modelos que no se habían ajustado con su etiqueta en esa partición.

La selección se hizo con Pearson sobre la concatenación de todas esas predicciones, **OOF ALL**, para aproximar el objetivo de la evaluación final. También se guardaron medias entre folds y correlaciones por dataset, pero no fueron el criterio principal.

Global y especialistas compartieron la representación de cada fold. Los nuevos IDF de A/C se ajustaron con todas las frases del entrenamiento externo, sin validación; cada regresor especialista recibió únicamente las etiquetas de su grupo. Así se aisló el efecto de especializar el regresor, sin añadir otro ajuste de IDF por dominio.

Los cinco grupos de entrenamiento distintos —general, tres individuales y MSRpar+Europarl— se entrenaron una sola vez por fold y algoritmo. Las mezclas reutilizaron sus predicciones: **100 ajustes CV**, en lugar de otra búsqueda de miles de configuraciones.

Se prefirió la mayor correlación OOF ALL. Para diferencias de hasta 0,0001 se favorecieron menor alpha y menos expertos. Todas las elecciones quedaron guardadas antes de leer test. Las comparaciones finales global, individual pura, agrupada pura y mezcla seleccionada se habían definido previamente.

Las predicciones de los componentes se mezclan sin recortar y se aplica `clip(0,5)` una sola vez al final en test. Promediar componentes ya recortados no es, en general, equivalente.

### 6.4. Resultados por estrategia

| Modelo y estrategia | OOF ALL | Test ALL |
|---|---:|---:|
| HGB general | 0,882825 | 0,795715 |
| HGB individual puro | 0,891978 | 0,822488 |
| HGB agrupado puro | 0,890905 | 0,810288 |
| **HGB: 75 % individual + 25 % general** | **0,895184** | **0,822012** |
| LightGBM general | 0,886602 | 0,796263 |
| LightGBM individual puro | 0,888815 | 0,813311 |
| LightGBM agrupado puro | 0,889328 | 0,809075 |
| LightGBM: 50 % individual + 50 % general | 0,893066 | 0,812470 |

La configuración elegida es **HGB con alpha=0,75**, porque obtuvo el mejor OOF ALL. El especialista puro obtuvo un test ligeramente mayor, pero no sustituyó a la mezcla elegida con train. El resultado principal es, por tanto, **0,822012**, superior al objetivo de 0,8.

La inferencia final utiliza cuatro HGB: un general y tres especialistas. Para los conjuntos conocidos:

```text
MSRpar      → 0.25 × general + 0.75 × especialista MSRpar
MSRvid      → 0.25 × general + 0.75 × especialista MSRvid
SMTeuroparl → 0.25 × general + 0.75 × especialista SMTeuroparl
OnWN        → general
SMTnews     → general
```

### 6.5. Interpretación de la mejora

| Conjunto de test | HGB general: Pearson | HGB seleccionado: Pearson |
|---|---:|---:|
| MSRpar | 0,691792 | 0,711288 |
| MSRvid | 0,876908 | 0,877207 |
| SMTeuroparl | 0,571249 | 0,598192 |
| OnWN | 0,690454 | 0,690454 |
| SMTnews | 0,581120 | 0,581120 |
| **ALL** | **0,795715** | **0,822012** |

Las 1.149 predicciones de OnWN y SMTnews permanecieron exactamente iguales por el fallback general. La mejora procede de los conjuntos con entrenamiento.

También cambió la escala de las predicciones entre fuentes. En Europarl, la media predicha pasó de 3,9097 a 4,2495, más próxima a la media humana 4,5496; en MSRpar pasó de 3,4026 a 3,3026, frente a una media humana 3,2707. Estos son diagnósticos posteriores: no se aplicaron correcciones calculadas con las medias de test.

Pearson ALL incorpora tanto la variación interna como la relación entre ejemplos de distintos conjuntos. Por eso puede mejorar más que la media de correlaciones por dataset, que pasó de 0,682305 a 0,691652. Un desplazamiento global común no cambiaría Pearson; aquí los especialistas aprendieron comportamientos diferentes a partir de las etiquetas de cada fuente.

La agrupación MSRpar+Europarl mejoró al general en ALL, pero rindió peor que mantener especialistas independientes. Con estos datos, juntar más ejemplos de esas dos procedencias no compensó la pérdida de especialización. La subida final a 0,822 no puede atribuirse íntegramente a las nuevas características: también depende de este cambio de estrategia de modelado.

## 7. Alcance y límites metodológicos

- **Selección condicionada.** Los parámetros HGB iniciales, la lista de características y después los parámetros de los regresores proceden de decisiones anteriores con train. Las evaluaciones posteriores no anidan de nuevo todo el proceso de selección.
- **IDF original.** Las 148 columnas iniciales se habían calculado con pesos ajustados sobre todo train, antes de CV. A/C sí se reajustaron dentro de los folds en las rondas posteriores. Ninguno de esos pesos se estimó con test, pero la CV original reutiliza estadísticas de las entradas de validación.
- **Comparabilidad de CV.** La selección de 40 utilizó listas distintas por fold; las rondas siguientes usaron una lista fija. Los especialistas emplearon folds estratificados y seleccionaron por OOF ALL, mientras que el grid global utilizó KFold y media de correlaciones. Para medir cada cambio debe usarse su baseline dentro del mismo experimento.
- **Test consultado en varias etapas.** En cada ronda se congeló la elección con train antes de evaluar esa ronda en test. Sin embargo, durante el desarrollo se consultó el mismo test varias veces. El 0,822012 es un resultado experimental sobre ese benchmark, no una evaluación de un holdout que nunca se hubiera observado a lo largo del proyecto.
- **Dependencia del procesamiento.** Lemmas, entidades, roles y cantidades dependen del parser. WordNet compara sentidos posibles sin resolver siempre la ambigüedad contextual. Las nuevas características son aproximaciones medibles, no representaciones completas del significado.
- **Dominios sin train.** La estrategia no aprende especialistas etiquetados para OnWN ni SMTnews. Su comportamiento sigue dependiendo del modelo general.
- **Importancia específica del modelo.** La selección por permutación se guio con HGB; sus resultados no establecen una lista universal de características óptimas para cualquier regresor.

## 8. Archivos que respaldan el documento y reproducción

Los nombres de columnas y resultados de esta memoria proceden de los siguientes archivos del repositorio:

| Bloque | Código | Evidencia guardada |
|---|---|---|
| Reducción 148 → 40 | [select_features.py](sts/select_features.py) | [Curva por tamaño](results/feature_selection/selection_curve.csv), [ranking](results/feature_selection/permutation_importance.csv), [lista exacta de 40](results/feature_selection/selected_features.json) |
| Alineamiento y cobertura | [alignment.py](sts/alignment.py) | [Ablaciones A/C/N](results/feature_extensions/cv_results.csv) |
| Números contextualizados | [contextual_numbers.py](sts/contextual_numbers.py) | [Resultados de la primera extensión](results/feature_extensions/model_results.csv) |
| Predicados y contradicción | [predicate_features.py](sts/predicate_features.py) | [Ablaciones A/P/L](results/predicate_extensions/cv_results.csv), [lista de 44](results/predicate_extensions/selected_features.json) |
| Regresores y grid amplio | [models.py](sts/models.py), [search_grids.py](sts/search_grids.py), [grid_search.py](sts/grid_search.py) | [Ganadores del grid](results/wide_grid/best_models.json), [resultados globales](results/wide_grid/model_results.csv) |
| Especialistas y mezclas | [domain_experts.py](sts/domain_experts.py), [domain_models.py](sts/domain_models.py) | [OOF por estrategia](results/domain_models/cv_results.csv), [selección final](results/domain_models/selected_strategy.json), [resultados finales](results/domain_models/model_results.csv) |

Los experimentos posteriores pueden ejecutarse desde la raíz del proyecto:

```bash
# Previsualizar el coste sin entrenar ni preparar NLP.
.venv/bin/python -m sts.domain_models --dry-run

# Comparar estrategias por dominio con los parámetros ya elegidos.
.venv/bin/python -u -m sts.domain_models --jobs 4 --resume --evaluate-test --out results/domain_models

# Repetir la búsqueda amplia o reanudarla con una configuración compatible.
.venv/bin/python -u -m sts.grid_search --grid wide --jobs 4 --resume --evaluate-test --out results/wide_grid
```

Las cachés y checkpoints existentes se reutilizan cuando la configuración es compatible. Para una ejecución nueva debe utilizarse otro directorio de salida. Las versiones y parámetros concretos constan en los manifiestos.

La reducción histórica de 148 características utilizó las matrices de aquella etapa. Actualmente `load_features()` incorpora las cinco extensiones hasta 153 columnas. Por ello, ejecutar de nuevo el selector sin aislar las extensiones no reproduce exactamente el punto de partida histórico; los CSV y manifiestos de `results/feature_selection/` conservan la evidencia de ese experimento.

La evolución principal observada en test fue:

| Etapa | Características | Test ALL |
|---|---:|---:|
| HGB de referencia completo | 148 | 0,781773 |
| HGB con selección por permutación | 40 | 0,787181 |
| HGB con C y N | 42 | 0,791458 |
| HGB con A, C, N y P | 44 | 0,796348 |
| LightGBM global del grid amplio | 44 | 0,796263 |
| **HGB con especialistas y mezcla elegida en train** | **44** | **0,822012** |
