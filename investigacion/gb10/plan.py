"""Plan de Minigolfo para una GB10. Funciona con Python estándar y no inicia trabajos."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "resultados/gb10"
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
PARQUET = ROOT / "datos/data/train-00000-of-00004.parquet"
DATA_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
CONTROL = "ab20aa9bd5613e848d2ba54f68bcc8bc413c8627"  # Cauce Léxico, EduardGilM
BATCH, LENGTH, STEPS = 25, 1000, 20_000
FORK = STEPS // 2
CUTS = {STEPS * p // 100: p for p in (10, 25, 50, 75, 100)}
LIMIT = 3 * 10**17
PARAMETERS = 97_989_712
WIDTH, HIDDEN, LAYERS, POINTER = 768, 2176, 12, 64
VOCAB, PAIRS = 16_384, 65_536
SUFFIX, VALUE_MIX = 5, 0.125
ARMS = ("control", "idiomas", "copia", "valores", "normuon", "idiomas-copia")
PRIMARY = ("control", "idiomas", "idiomas-copia", "normuon")


def language_weights(step):
    """Pesos ES y CA/GL/EU. Se normalizan con las cuotas globales, nunca por microlote."""
    alpha = .5 * min(1., max(0., (step - FORK) / (STEPS / 4)))
    a, b = (4 / 7)**alpha, 2**alpha
    z = .7*a + .3*b
    return a/z, b/z


def switches(arm, step):
    if arm not in ("prefijo", *ARMS) or not 1 <= step <= STEPS:
        raise ValueError("Variante o paso fuera de protocolo")
    active = arm.split("-") if step > FORK else []
    return {
        "pesos": language_weights(step) if "idiomas" in active else None,
        "sufijo": SUFFIX if "copia" in active else 0,
        "mezcla": VALUE_MIX if "valores" in active else 0.,
        "normuon": "normuon" in active,
    }


def budget(arm):
    """Recuento de Cauce (ab20aa9) más el trabajo específico de cada segunda mitad."""
    final = switches(arm, STEPS)
    tokens = BATCH * LENGTH * STEPS
    tail = tokens // 2
    mats = ((3*WIDTH, WIDTH), (WIDTH, WIDTH), (HIDDEN, WIDTH), (WIDTH, HIDDEN))
    muon = 10 * LAYERS * sum(min(m,n)**2 * (2*max(m,n) + min(m,n)) for m,n in mats)
    parts = {
        "modelo": 6 * (PARAMETERS - VOCAB*WIDTH - PAIRS*64) * tokens,
        "atencion_y_copia": 6 * ((LENGTH+1)*WIDTH*LAYERS + LENGTH*POINTER) * tokens,
        "muon": muon * STEPS,
        "ema": 3 * PARAMETERS * STEPS,
        "indices": 16 * tokens,
    }
    base = sum(parts.values())
    if final["pesos"]:
        parts["idiomas"] = 4 * tail
    if final["sufijo"]:
        # Incluye una provisión para máscaras, multiplicaciones, reducciones y sus gradientes.
        parts["sufijo"] = (32*LENGTH + 48) * tail
    if final["mezcla"]:
        parts["valores"] = 6 * (LAYERS-1) * WIDTH * tail
    if final["normuon"]:
        parts["normuon"] = 12 * LAYERS * sum(m*(n+1) for m,n in mats) * (STEPS-FORK)
    total = sum(parts.values())
    dense = 6 * PARAMETERS * tokens
    if max(total, dense) > LIMIT:
        raise ValueError(f"{arm} excede el presupuesto de Minigolfo")
    # Comprueba que incluso contando los extras los cinco cortes redondean al mismo paso.
    for expected, pct in CUTS.items():
        goal = Fraction(total * pct, 100)
        head_cost = Fraction(base, 2)
        step = goal * FORK / head_cost if goal <= head_cost else (
            FORK + (goal-head_cost)*(STEPS-FORK)/(total-head_cost))
        if round(step) != expected:
            raise ValueError(f"Hay que recalcular el corte del {pct} % para {arm}")
    return dict(parametros=PARAMETERS, activos=PARAMETERS, tokens=tokens, flops_6nd=dense,
                flops=total, desglose=parts, margen=LIMIT-total, flops_prefijo=base//2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variantes", nargs="+", choices=ARMS, default=PRIMARY)
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--micro", type=int, choices=(1, 5, 25), default=25)
    parser.add_argument("--tokens-por-s", type=float, help="Velocidad medida localmente tras compilar")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.tokens_por_s is not None and not 0 < args.tokens_por_s < float("inf"):
        parser.error("--tokens-por-s debe ser positivo y finito")
    if len(set(args.variantes)) != len(args.variantes):
        parser.error("Hay variantes repetidas")
    arms = {name: budget(name) for name in args.variantes}
    physical = (FORK + len(arms)*(STEPS-FORK)) * BATCH * LENGTH
    plan = dict(control=CONTROL, semilla=args.semilla, micro=args.micro, etapas=arms,
                pasos_por_corte={str(p): s for s,p in CUTS.items()},
                tokens_a_procesar=physical, tokens_sin_compartir=len(arms)*STEPS*BATCH*LENGTH)
    if args.tokens_por_s:
        plan["horas_estimadas_sin_evaluar"] = physical/args.tokens_por_s/3600
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    print("Plan local · sin lanzar entrenamientos")
    for name, cfg in arms.items():
        print(f"{name:16} {cfg['flops']:.7e} FLOPs por ejecución completa")
    print(f"{physical:,} tokens físicos frente a {plan['tokens_sin_compartir']:,} sin prefijo compartido")
    if args.tokens_por_s:
        print(f"Estimación sin evaluación ni compilación: {plan['horas_estimadas_sin_evaluar']:.2f} h")
    for name in ("prefijo", *arms):
        print(f"python -m investigacion.gb10.entrenar {name} --semilla {args.semilla} --micro {args.micro}")


if __name__ == "__main__":
    main()
