# Golfo-Titán v4

Arquitectura neural autocontenida para el ranking oficial de Minigolfo (`<= 500.000` filas distintas en orden secuencial, `<= 3 × 10¹⁷` FLOPs, `max_length=1000`, `prefix_token_id=1`, evaluación FP32).

## Qué cambia respecto a `alberti-v4` / `moe128g-ns5`

Partiendo del tronco probado `18L × d=512` (`Q=384 / KV=128`, `18/18 MoE-128×160 top-6 + shared=576`, `2 VE`, `3 Engram`, `MorphEmbed+MoS-Morph`, `ROSA`, `CausalDeltaReadoutV2`, `1,53` épocas con dropout acoplado a época y Domain Annealing 3 fases), **Golfo-Titán v4** introduce 4 mejoras quirúrgicas auditadas bajo `max(6ND, FlopCounterMode MATH+X) <= 3e17`:

1. **NorMuon Polar Express 5 + 1 iteración de pulido (`6` pasos, `safety=1,01`)** tanto en las matrices 2D del tronco como en los 36 tensores 3D de expertos (`128 × 160 × 512`), reduciendo el error espectral `MAE(|sv-1|)` en BF16 de `0,2687` (`NS-5`) a **`0,0703`** (`3,8×` más exacto, `0 FLOPs` extra en `6ND`).
2. **Cautious Weight Decay en `SafeAdEMAMixOptim`** para las matrices densas auxiliares (`head`, `mos_base`, `pointer*`, `lex_proj*`, `engram k/v_proj`, `delta_*`), evitando degradar pesos alineados con la actualización.
3. **Hashing `lowbias32` sin colisiones algebraicas** en las 10 tablas de `lex_v6` y los 3 `EngramModule` (con signo count-sketch independiente), sustituyendo la tabla 8 (5-grama canónico ~95 % hapax) por la **juntura morfológica UTF-8 `(prev_suf3, cur_pre3, cur_suf2)`** con `suffix2_table` (aglutinación en euskera y clíticos CA/GL/ES).
4. **`lag3` causal en embeddings** + **rama 12 de continuidad markoviana `u[t,j]`** integrada en el router CopyAbstain de 12 ramas, más `forward_with_state()` determinista FP32 (`future_diff = 0,0` exacto en CPU y GPU FP32) y colchón de `~1,3 PF` (`763.904` filas = `11.936 × 64`, `filas_repetidas = 263.904`).

## Comando de entrenamiento

```bash
python investigacion/v4/train_v4.py \
  --preset golfo_titan_v4 \
  --out resultados/v4/golfo-titan-v4-s101 \
  --cache-dir resultados/frontera/cache \
  --seed 101 \
  --max-rows 763904 \
  --wrap-rows 500000 \
  --batch 64 \
  --micro 32
```

Ver [NOTICE](NOTICE) para atribuciones completas Apache-2.0.
