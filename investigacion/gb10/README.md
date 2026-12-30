# Protocolo local de Minigolfo en NVIDIA GB10

Guía de ejecución y reproducibilidad de los experimentos de Minigolfo en una sola **NVIDIA GB10** sobre el control [Cauce Léxico](https://github.com/cervanteslabs/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce) (`ab20aa9`, Apache-2.0, EduardGilM).

- Fundamento experimental e hipótesis: [informe-grok.md](informe-grok.md)
- Estudio de los diez mejores envíos del ranking: [top-10-grok.md](top-10-grok.md)

## Requisitos y entorno

Los comandos se ejecutan desde la raíz del repositorio usando el entorno aislado `.venv` descrito en [requirements.txt](requirements.txt) (Linux `aarch64`, Python 3.12, `torch==2.14.1+cu130`, `transformers==4.57.6`, `lm_eval[hf]==0.4.13`, `datasets==4.4.2`).

Para activar el entorno, limitar hilos de CPU y facilitar las cabeceras locales de Python 3.12 que necesita `torch.compile`:

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=2
export HF_MODULES_CACHE="$PWD/resultados/gb10/modulos_hf"
export PYTHONUNBUFFERED=1
export CPATH="$PWD/resultados/gb10/includes/usr/include/python3.12:$PWD/resultados/gb10/includes/usr/include${CPATH:+:$CPATH}"
export PATH="$PWD/.venv/bin:$PATH"
```

> [!NOTE]
> La GB10 usa memoria unificada entre CPU y GPU y suele estar compartida con otros procesos. El entrenador protege el acceso con un bloqueo en `resultados/gb10/.entrenamiento.lock` y alcanza un pico de ~12,2 GiB de VRAM en BF16. Conviene evitar ejecuciones simultáneas de entrenamiento y `lm_eval` si la memoria disponible es ajustada.

## Verificaciones previas

Comprobación del tokenizador oficial, examen v1.2, Parquet de Minigolfo, presupuestos de FLOPs y pruebas unitarias:

```bash
.venv/bin/python tokenizer/spanislm-16k-baseline/verify.py
.venv/bin/python evals/bpb_heldout/tools/verify_bpb_heldout.py
.venv/bin/python -m investigacion.gb10.entrenar comprobar
.venv/bin/python -m investigacion.gb10.plan --tokens-por-s 23500
.venv/bin/python -m unittest discover -s tests -v
```

Con GPU disponible también se puede validar la entropía cruzada en Triton frente a PyTorch:

```bash
GB10_TEST_CUDA=1 .venv/bin/python -m unittest tests.test_investigacion_gb10.EntropiaCuda -v
```

## 1 · Diagnóstico congelado (sin entrenar)

Mide el efecto inmediato de reforzar la copia causal al repetir cinco tokens (`copy_suffix=5`, factor 2 con renormalización exacta de la mezcla) sobre los pesos publicados de Cauce Léxico (`ck_075` y `ck_100`), sin reentrenar:

```bash
# Descarga y verificación SHA-256 (sin ejecutar código externo)
.venv/bin/python -m investigacion.gb10.congelado --descargar

# Evaluación oficial v1.2 con muestras por documento para bootstrap pareado
for rama in control copia; do
  .venv/bin/python -u evals/bpb_heldout/tools/evaluar_ejecucion.py \
    "resultados/gb10/congelado/$rama" \
    --cortes ck_075 ck_100 \
    --salida "resultados/gb10/congelado/eval-$rama" \
    --batch-size 4 --device cuda:0 \
    --model-args-extra trust_remote_code=True,dtype=float32 \
    --log-samples
done

# Comparación pareada (10.000 réplicas estratificadas por lengua y fuente)
.venv/bin/python -m investigacion.gb10.comparar --congelado
```

El resumen y los detalles por lengua y estrato se guardan en `resultados/gb10/congelado/comparaciones/`.

## 2 · Protocolo de prefijo compartido y ramas

Todas las ejecuciones conservan el orden exacto de las 500.000 filas de Minigolfo (`rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`), el tokenizador oficial de 16.384 tokens, los 97.989.712 parámetros, el lote de 25 filas × 1.000 tokens (20.000 pasos) y el presupuesto máximo de 3 × 10¹⁷ FLOPs.

1. **`prefijo` (pasos 1 a 10.000):** entrena la primera mitad común (250 M tokens), exporta `ck_010`, `ck_025` y `ck_050` con pesos EMA y guarda en `resume.pt` el estado completo (pesos de entrenamiento, EMA, estado de AdamW, buffers de Muon, momentos por fila, generadores RNG de CPU/CUDA, receta con huellas SHA-256 del código y de los cortes).
2. **Ramas (pasos 10.001 a 20.000):** parten del `resume.pt` inmutable del paso 10.000, heredan con verificación SHA-256 los tres primeros cortes y activan su intervención solo en la segunda mitad:

| Variante | Plan | Cambio a partir del paso 10.001 | FLOPs totales |
|---|---|---|---:|
| `control` | Principal | Ninguno (control local de Cauce Léxico) | 2,96878 × 10¹⁷ |
| `idiomas` | Principal | Ponderación progresiva por lengua (α: 0 → 0,5 en 50–75 %, fija en 75–100 %) | 2,96878 × 10¹⁷ |
| `idiomas-copia` | Principal | Ponderación por lengua + refuerzo de copia por sufijo de 5 tokens | 2,96886 × 10¹⁷ |
| `normuon` | Principal | Segundo momento por fila (β₂ = 0,95) tras Newton–Schulz conservando norma Frobenius | 2,96886 × 10¹⁷ |
| `copia` | Aislada | Solo refuerzo de copia por sufijo de 5 tokens | 2,96886 × 10¹⁷ |
| `valores` | Aislada | Solo mezcla residual fija de valores de la primera atención (`1/8`) | 2,96891 × 10¹⁷ |

### Comandos de entrenamiento

```bash
# 1) Tramo común hasta el 50 % (paso 10.000)
.venv/bin/python -u -m investigacion.gb10.entrenar prefijo --semilla 101 --micro 25 \
  >> resultados/gb10/prefijo-s101.log 2>&1

# 2) Ramas principales desde el paso 10.000 hasta el 20.000
for rama in control idiomas idiomas-copia normuon; do
  .venv/bin/python -u -m investigacion.gb10.entrenar "$rama" --semilla 101 --micro 25 \
    >> "resultados/gb10/${rama}-s101.log" 2>&1
done
```

**Reanudación:** el entrenador guarda `resume.pt` de forma atómica en los pasos 40, 10.040, cada 500 pasos, en los cinco cortes y en `--hasta`. Si un proceso se interrumpe, basta repetir exactamente el mismo comando. No se deben modificar los cinco ficheros de código registrados en `receta.json` (`plan.py`, `modeling_cauce.py`, `optim.py`, `entrenar.py`, `entropia.py`) durante una campaña en curso, porque la reanudación verifica sus huellas SHA-256.

## 3 · Evaluación y comparación de ramas

Una vez completada una rama, se evalúan sus cinco cortes con el examen oficial v1.2 y `--log-samples`:

```bash
for rama in control idiomas idiomas-copia normuon; do
  .venv/bin/python -u evals/bpb_heldout/tools/evaluar_ejecucion.py \
    "resultados/gb10/principal/s101/$rama" \
    --salida "resultados/gb10/principal/s101/eval-$rama" \
    --batch-size 4 --device cuda:0 \
    --model-args-extra trust_remote_code=True,dtype=float32 \
    --log-samples
done

# Verificación de recetas/huellas y contraste pareado en ck_075 y ck_100
.venv/bin/python -m investigacion.gb10.comparar \
  --grupo principal --semilla 101 \
  --variantes control idiomas idiomas-copia normuon
```

La salida consolidada queda en `resultados/gb10/principal/s101/comparaciones/tabla.md` y `resumen.json`.

## 4 · Instantánea reproducible del top 10

Para verificar los 50 JSON públicos (cinco cortes de los diez mejores envíos del commit `2cccc45`) con el validador oficial sin descargar modelos:

```bash
python3 -m investigacion.gb10.referencias --descargar
```

## Atribución y reglas

- Arquitectura base y receta de entrenamiento: adaptación de [Cauce Léxico](https://github.com/cervanteslabs/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce) de EduardGilM (licencia Apache-2.0).
- Ideas evaluadas en las ramas: ponderación por lengua inspirada en [Brétema](https://github.com/cervanteslabs/parametro-golfo/pull/75), segundo momento por fila inspirado en [NorMuon](https://arxiv.org/abs/2510.05491) y mezcla residual de valores inspirada en [Value Residual Learning](https://aclanthology.org/2025.acl-long.1375/).
- El examen en `evals/bpb_heldout/data/` se utiliza únicamente para evaluar configuraciones ya fijadas y nunca para entrenar ni ajustar hiperparámetros.
