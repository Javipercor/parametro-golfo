"""Prepara la comparación de copia sin entrenar y sin ejecutar código de la descarga."""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import torch
from safetensors.torch import load_file

from . import plan as p
from .entrenar import HERE, build_model, digest, tokenizer

SOURCE = "https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101"
# Huellas de los pesos de EduardGilM, ab20aa9:cauce/resumen_lexico.json.
SHA = {
    "ck_075": "8377d1ab70df10d1763cf5c563046a5457c2b48766ceb52c69e6395696a03e20",
    "ck_100": "76152a0c8f9115478e14765ce4f6a8d6605e37f441663122f3e8abe2b6ab3561",
}
ROOT = p.RESULTS / "congelado"


def check(path, cut, suffix):
    cfg = json.loads((path/"config.json").read_text())
    if (digest(path/"model.safetensors") != SHA[cut]
            or digest(path/"tokenizer.json") != p.TOKENIZER_SHA
            or digest(path/"modeling_cauce.py") != digest(HERE/"modeling_cauce.py")
            or cfg.get("copy_suffix") != suffix or cfg.get("value_mix") != 0
            or cfg.get("max_position_embeddings") != p.LENGTH):
        raise ValueError(f"{path} no coincide con los pesos, código o configuración esperados")


def prepare(cut, download):
    paths = [(ROOT/arm/cut, n) for arm,n in (("control", 0), ("copia", p.SUFFIX))]
    for path, suffix in paths:
        if path.exists():
            check(path, cut, suffix)
    if all(path.exists() for path,_ in paths):
        return
    if not download:
        raise FileNotFoundError(f"Falta {cut}. Usa --descargar para preparar las dos versiones")
    tok = tokenizer()
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder)
        archive = tmp/"pesos.zip"
        weights = tmp/"model.safetensors"
        with urlopen(f"{SOURCE}/{cut}.zip", timeout=120) as response, archive.open("wb") as target:
            shutil.copyfileobj(response, target)
        with zipfile.ZipFile(archive) as z:
            name = f"{cut}/model.safetensors"
            if z.getinfo(name).file_size > 400_000_000:
                raise ValueError("Tamaño de pesos inesperado")
            with z.open(name) as src, weights.open("wb") as target:
                shutil.copyfileobj(src, target)
        if digest(weights) != SHA[cut]:
            raise ValueError(f"Pesos incorrectos en {cut}")
        with torch.device("meta"):
            net = build_model()
        net.load_state_dict(load_file(weights), strict=True, assign=True)
        for path, suffix in paths:
            if path.exists():
                continue
            stage = tmp/path.parent.name
            net.config.copy_suffix = suffix
            net.config.architectures = ["CauceLM"]
            net.config.auto_map = {"AutoConfig": "modeling_cauce.CauceConfig",
                                   "AutoModelForCausalLM": "modeling_cauce.CauceLM"}
            net.config.save_pretrained(stage)
            tok.save_pretrained(stage)
            shutil.copyfile(p.TOKENIZER, stage/"tokenizer.json")
            shutil.copyfile(HERE/"modeling_cauce.py", stage/"modeling_cauce.py")
            shutil.copyfile(weights, stage/"model.safetensors")
            check(stage, cut, suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descargar", action="store_true", help="Descarga solo los cortes que falten")
    parser.add_argument("--cortes", choices=list(SHA), nargs="+", default=list(SHA))
    args = parser.parse_args()
    for cut in args.cortes:
        prepare(cut, args.descargar)
        print(f"{cut} · pesos oficiales idénticos en control y copia. Sin evaluar.", flush=True)


if __name__ == "__main__":
    main()
