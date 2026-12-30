"""Compara cortes ya evaluados y guarda las diferencias con bootstrap pareado."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

from evals.bpb_heldout.tools import evaluar_ejecucion as ev
from evals.bpb_heldout.tools import contexto_core as core
from . import plan as p

TOOLS = p.ROOT / "evals/bpb_heldout/tools"
EXTRA = "trust_remote_code=True,dtype=float32"
REPLICATES = 10_000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_training(root, arm, seed, prefix_sha):
    folder = root / arm
    summary = read(folder / "resumen.json")
    expected = dict(p.budget(arm), semilla=seed, variante=arm, etapa="minigolfo", parcial=False,
                    revision=p.REVISION, tokenizador_sha256=p.TOKENIZER_SHA, parquet_sha256=p.DATA_SHA,
                    sha256_estado_comun=prefix_sha, pasos=p.STEPS, lote=p.BATCH, contexto=p.LENGTH)
    prefix = read(root / "prefijo/receta.json")
    for key in ("micro", "gpu", "torch", "cuda", "transformers", "compilar", "entropia", "codigo"):
        expected[key] = prefix[key]
    if any(summary.get(k) != v for k,v in expected.items()):
        raise ValueError(f"{arm} no comparte el protocolo, el estado común o el presupuesto esperado")
    for cut in ev.CORTES:
        checkpoint = folder / cut
        if digest(checkpoint/"model.safetensors") != summary["sha256_safetensors"][cut]:
            raise ValueError(f"Pesos cambiados en {checkpoint}")
        if digest(checkpoint/"modeling_cauce.py") != summary["codigo"]["modeling_cauce.py"]:
            raise ValueError(f"Código cambiado en {checkpoint}")
        if digest(checkpoint/"tokenizer.json") != p.TOKENIZER_SHA:
            raise ValueError(f"Tokenizador cambiado en {checkpoint}")
        if cut in ev.CORTES[:3]:
            shared = root / "prefijo" / cut
            for name in ("config.json", "model.safetensors", "modeling_cauce.py", "tokenizer.json"):
                if digest(shared/name) != digest(checkpoint/name):
                    raise ValueError(f"{arm} no coincide con el prefijo en {cut}/{name}")
        cfg = read(checkpoint/"config.json")
        flags = p.switches(arm, int(cut[3:])*p.STEPS//100)
        if cfg["copy_suffix"] != flags["sufijo"] or cfg["value_mix"] != flags["mezcla"]:
            raise ValueError(f"Variante equivocada en {checkpoint}")
    return summary


def collect(root, arm, cuts):
    out = root / f"eval-{arm}"
    plan = ev.evaluar_ejecucion(root / arm, out, cortes=cuts, model_args_extra=EXTRA,
                                log_samples=True, dry_run=True)
    records = {}
    for action in plan["acciones"]:
        cut = action["corte"]
        if action["accion"] != "reutilizar":
            raise ValueError(f"Falta evaluar {arm}/{cut}")
        path = Path(action["resultado_json"])
        data = json.loads(path.read_text(), parse_float=Decimal)
        if data.get("lm_eval_version") != "0.4.13":
            raise ValueError(f"Versión de lm_eval incorrecta en {path}")
        scores = ev.validar_bpb(data, read(ev.MANIFEST))
        weighted = sum(Decimal(str(w))*scores[k] for k,w in ev.PESOS.items())
        records[cut] = dict(ponderado=str(weighted), lenguas={k:str(v) for k,v in scores.items()},
                            archivo=str(path.relative_to(root)), sha256=digest(path))
    return records


def paired_docs(a, b):
    maps = []
    for path in (a, b):
        run = core.cargar_run(path)
        errors, warnings = core.validar_run(run, read(ev.MANIFEST))
        if errors or warnings:
            raise ValueError(f"Revisar {path}. {errors + warnings}")
        docs = {(r["lang"], r["id"]): r for r in run["docs"]}
        if len(docs) != len(run["docs"]):
            raise ValueError("Identificadores duplicados")
        maps.append(docs)
    first, second = maps
    if first.keys() != second.keys():
        raise ValueError("Los documentos de las dos ejecuciones no coinciden")
    counts = dict(mejor=0, peor=0, igual=0)
    for key, x in first.items():
        y = second[key]
        if (x["text"], x["source_set"], x["bytes"]) != (y["text"], y["source_set"], y["bytes"]):
            raise ValueError(f"Texto o fuente distintos en {key}")
        delta = x["bits"] - y["bits"]
        counts["mejor" if delta < 0 else "peor" if delta > 0 else "igual"] += 1
    return counts


def contrast(root, dest, results, arm, base, cut):
    a, b = [root / f"eval-{name}" / cut for name in (arm, base)]
    counts = paired_docs(a, b)
    target = dest / f"{arm}_vs_{base}_{cut}.json"
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)/target.name
        subprocess.run([sys.executable, str(TOOLS/"bootstrap_pareado.py"), "--run-a", str(a),
                        "--run-b", str(b), "--repo", str(p.ROOT), "--replicates", str(REPLICATES),
                        "--seed", "20261228", "--json", str(tmp)], check=True, stdout=subprocess.DEVNULL)
        result = read(tmp)
        for tag in (arm, base):
            field = "a" if tag == arm else "b"
            observed = result["punto"]["ponderado"][field]
            expected = float(results[tag][cut]["ponderado"])
            if not math.isclose(expected, observed, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Las muestras de {tag}/{cut} no reproducen su BPB")
        tmp.replace(target)
    return dict(candidato=arm, referencia=base, corte=cut, documentos=counts,
                delta=result["ponderado"]["punto"], ic95=result["ponderado"]["ic95"],
                por_lengua={k:v["punto"] for k,v in result["por_lengua"].items()},
                detalle=target.name)


def table(data):
    def fmt(x, signed=False):
        return format(Decimal(str(x)), "+.7f" if signed else ".7f").replace(".", ",")

    source = "Pesos publicados de EduardGilM, sin entrenar" if data["congelado"] else (
        f"Entrenamiento propio en la GB10, semilla {data['semilla']}")
    lines = [f"# {source}", "", "Examen v1.2 completo en cada corte mostrado. Menor BPB es mejor.", "",
             "| Rama | Corte | ES | CA | GL | EU | Ponderado |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, scores in data["resultados"].items():
        for cut, values in scores.items():
            items = [fmt(values["lenguas"][lang]) for lang in ev.PESOS]
            items.append("**"+fmt(values["ponderado"])+"**")
            lines.append(f"| {arm} | {int(cut[3:])} % | "+" | ".join(items)+" |")
    replicates = f"{REPLICATES:,}".replace(",", ".")
    lines += ["", "## Diferencias por pares", "",
              "Se resta la referencia al candidato. Un signo negativo favorece al candidato. "
              f"El intervalo usa {replicates} réplicas pareadas por lengua y fuente. "
              "Mide variación entre documentos. La variación entre semillas requiere otras ejecuciones.",
              "", "| Candidato − referencia | Corte | Δ BPB | IC 95 % | Docs mejor / peor / igual |",
              "|---|---:|---:|---:|---:|"]
    for item in data["pares"]:
        docs = " / ".join(str(item["documentos"][k]) for k in ("mejor", "peor", "igual"))
        lo, hi = item["ic95"]
        lines.append(f"| [{item['candidato']} − {item['referencia']}]({item['detalle']}) | "
                     f"{int(item['corte'][3:])} % | {fmt(item['delta'], True)} | "
                     f"[{fmt(lo, True)}, {fmt(hi, True)}] | {docs} |")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--congelado", action="store_true")
    parser.add_argument("--grupo", default="principal")
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--variantes", nargs="+", choices=p.ARMS)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.grupo):
        parser.error("Nombre de grupo inválido")
    training = {}
    if args.congelado:
        from . import congelado
        if args.variantes or args.semilla != 101 or args.grupo != "principal":
            parser.error("--congelado usa únicamente el par publicado de semilla 101")
        root = congelado.ROOT
        arms = ("control", "copia")
        cuts = ev.CORTES[-2:]
        for cut in cuts:
            congelado.prepare(cut, download=False)
    else:
        root = p.RESULTS / args.grupo / f"s{args.semilla}"
        arms = args.variantes or p.PRIMARY
        if "control" not in arms or len(set(arms)) != len(arms) or len(arms) < 2:
            parser.error("Incluye control y al menos una variante, sin repeticiones")
        cuts = ev.CORTES
        sha = digest(root/"prefijo/resume.pt")
        for arm in arms:
            training[arm] = verify_training(root, arm, args.semilla, sha)
    scores = {arm:collect(root, arm, cuts) for arm in arms}
    dest = root / "comparaciones"
    dest.mkdir(exist_ok=True)
    pairs = [(name, "control") for name in arms if name != "control"]
    if "idiomas" in arms and "idiomas-copia" in arms:
        pairs.append(("idiomas-copia", "idiomas"))
    diffs = [contrast(root, dest, scores, arm, base, cut)
             for arm, base in pairs for cut in ev.CORTES[-2:]]
    record = dict(congelado=args.congelado, semilla=args.semilla, resultados=scores,
                  pares=diffs, entrenamiento=training)
    report = table(record)
    (dest/"resumen.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    (dest/"tabla.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
