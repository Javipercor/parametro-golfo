"""Reproduce la instantánea del top 10 a partir de los JSON públicos, sin cargar modelos."""
import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from urllib.request import urlopen

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb
from .plan import RESULTS

TABLE = "2cccc45ba23cb4e25c5417986c746a3dc6fe6f10"
DEST = RESULTS / "referencias" / TABLE[:7]
GITHUB = "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo"
RELEASE = "https://github.com/EduardGilM/parametro-golfo/releases/download"
# Las ramas de envío son independientes de main. Se fijan por commit.
SUBMISSIONS = {
    "bretema": "b87f6c18c43e6143b24dd4e5ea7f3365bb79419a",
    "loop-74m-k2-copy": "196c08efa853356a2ed8e43e0e86078f2e2ef9e6",
    "normuon-v4-s101": "df0df588e4cbabb31d1753ece111869981314e4d",
    "doryneon": "d70ede7a2e2fd9a9a8c24b4c651975b4f7d2b9c9",
    "qwen3-muon-5080": "060dc50e27c9ad7e3aba23e7b91b70686f28189d",
}
TAGS = {
    "cauce-lexico": "cauce-lexico-s101",
    "cauce-libre": "cauce-libre-s101",
    "cauce-pares": "cauce-pares-s101",
    "hnet": "hnet-minigolfo-s101",
    "cauce": "cauce-minigolfo-s101",
}
CUTS = ("010", "025", "050", "075", "100")


def read_git(sha, path):
    return subprocess.run(["git", "show", f"{sha}:{path}"], capture_output=True, check=True).stdout


def leaderboard():
    table = read_git(TABLE, "leaderboard/LEADERBOARD.md").decode().split("## Todos los envíos", 1)[1]
    matches = re.findall(r"^\| (\d+) \| \[([^\]]+)\]\([^)]*/pull/(\d+)\) \| ([^|]+) \| \*\*([\d,]+)\*\*", table, re.M)
    rows = [dict(puesto=int(i), nombre=name, pr=int(pr), estado=status, tabla=score)
            for i, name, pr, status, score in matches[:10]]
    if [r["puesto"] for r in rows] != list(range(1, 11)):
        raise ValueError("No se pudieron leer los 10 primeros envíos")
    return rows


def source(name, cut):
    if name in SUBMISSIONS:
        sha = SUBMISSIONS[name]
        path = f"leaderboard/envios/2026-S53/{name}/bpb/ck_{cut}.json"
        return f"{GITHUB}/{sha}/{path}", (sha, path)
    return f"{RELEASE}/{TAGS[name]}/results_ck_{cut}.json", None


def verify(raw):
    record = json.loads(raw, parse_float=Decimal)
    scores = validar_bpb(record, json.loads(MANIFEST.read_text()))
    score = sum(Decimal(str(w))*scores[k] for k, w in PESOS.items())
    return dict(bpb=str(score), lenguas={k: str(v) for k,v in scores.items()},
                sha256=hashlib.sha256(raw).hexdigest())


def obtain(name, cut, download):
    uri, git = source(name, cut)
    dest = DEST / name / f"ck_{cut}.json"
    raw = dest.read_bytes() if dest.is_file() else None
    if not raw and git:
        try:
            raw = read_git(*git)
        except subprocess.CalledProcessError:
            pass
    if not raw:
        if not download:
            raise FileNotFoundError(f"Falta {name} ck_{cut}. Usa --descargar.")
        with urlopen(uri, timeout=60) as response:
            raw = response.read(4_000_000)
    result = verify(raw)
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(dest)
    return dict(url=uri, **result)


def validate_table(row, scores):
    exact = Decimal(scores["100"]["bpb"])
    if format(exact, ".4f").replace(".", ",") != row["tabla"]:
        raise ValueError(f"{row['nombre']} no cuadra con la clasificación")
    row["cortes"] = scores
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descargar", action="store_true", help="Descarga solo JSON públicos que falten")
    args = parser.parse_args()
    rows = leaderboard()
    data = dict(commit=TABLE, envios=rows)
    with ThreadPoolExecutor(max_workers=3) as pool:
        prev = Decimal(0)
        for row in rows:
            name = row["nombre"]
            jobs = {k: pool.submit(obtain, name, k, args.descargar) for k in CUTS}
            scores = {k: f.result() for k, f in jobs.items()}
            score = validate_table(row, scores)
            if score < prev:
                raise ValueError("Orden inconsistente")
            prev = score
            print(f"{name:20}", " ".join(f"{Decimal(c['bpb']):.6f}" for c in scores.values()), flush=True)
    target = DEST / "top-10.json"
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    print(target)


if __name__ == "__main__":
    main()
