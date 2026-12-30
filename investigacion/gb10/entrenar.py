"""Entrenamiento secuencial para una GPU. Véase README.md para los comandos.

Adaptación de Cauce Léxico (EduardGilM, ab20aa9, Apache-2.0) con un estado
común inmutable, cortes independientes y reanudación de las segundas mitades.
"""
import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import PreTrainedTokenizerFast, __version__ as transformers_version

from . import plan as p
from .modeling_cauce import CauceConfig, CauceLM
from .optim import Optim

LANGS = ("es", "ca", "gl", "eu")
HERE = Path(__file__).parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_data():
    """Carga una única pasada del Parquet oficial, en orden y sin convertirlo entero a int64."""
    if digest(p.PARQUET) != p.DATA_SHA:
        raise ValueError("El primer Parquet no coincide con la revisión oficial")
    count = p.STEPS * p.BATCH
    tokens = np.empty((count, p.LENGTH + 1), dtype=np.uint16)
    langs = np.empty(count, dtype=np.int64)
    file = pq.ParquetFile(p.PARQUET)
    if file.metadata.num_rows != count:
        raise ValueError("Número de filas incorrecto")
    offset = 0
    for batch in file.iter_batches(batch_size=5000, columns=["tokens", "lang"], use_threads=False):
        stop = offset + len(batch)
        col = batch.column(0)
        if not (col.value_lengths().to_numpy() == p.LENGTH + 1).all():
            raise ValueError("Bloque de longitud incorrecta")
        values = col.flatten().to_numpy()
        if values.min() < 0 or values.max() >= p.VOCAB:
            raise ValueError("ID de token fuera de vocabulario")
        tokens[offset:stop] = values.reshape(len(batch), -1)
        langs[offset:stop] = [LANGS.index(lang) for lang in batch.column(1).to_pylist()]
        offset = stop
    if offset != count or np.bincount(langs).tolist() != [350000, 50000, 50000, 50000]:
        raise ValueError("Mezcla lingüística incorrecta")
    return torch.from_numpy(tokens), torch.from_numpy(langs)


def tokenizer():
    if digest(p.TOKENIZER) != p.TOKENIZER_SHA:
        raise ValueError("El tokenizador no coincide con el oficial")
    return PreTrainedTokenizerFast(tokenizer_file=str(p.TOKENIZER), bos_token="<bos>",
                                   eos_token="<eos>", clean_up_tokenization_spaces=False)


def build_model():
    return CauceLM(CauceConfig(vocab_size=p.VOCAB, hidden_size=p.WIDTH, num_hidden_layers=p.LAYERS,
                               intermediate_size=p.HIDDEN, max_position_embeddings=p.LENGTH,
                               pointer=p.POINTER, pairs=p.PAIRS, tie_word_embeddings=False,
                               xsa=True, gated=True))


def check_budget(net, opt):
    if sum(t.numel() for t in net.parameters()) != p.PARAMETERS:
        raise ValueError("Revisar el recuento de parámetros")
    if opt.flops() * p.STEPS != p.budget("control")["desglose"]["muon"]:
        raise ValueError("Revisar el coste de Muon")
    for arm in p.ARMS:
        p.budget(arm)


def signature(args, gpu):
    return dict(control=p.CONTROL, semilla=args.semilla, micro=args.micro, lote=p.BATCH,
                pasos=p.STEPS, contexto=p.LENGTH, compilar=not args.sin_compilar, gpu=gpu,
                dataset=p.DATASET, revision=p.REVISION, parquet_sha256=p.DATA_SHA,
                tokenizador_sha256=p.TOKENIZER_SHA, torch=str(torch.__version__),
                cuda=torch.version.cuda, transformers=transformers_version,
                entropia="triton-16k" if not args.sin_compilar else "torch",
                codigo={f: digest(HERE/f) for f in ("plan.py", "modeling_cauce.py", "optim.py",
                                                     "entrenar.py", "entropia.py")})


def save_state(path, net, opt, ema, metadata):
    """El estado de optimización es distinto de los pesos EMA que se exportan."""
    state = dict(metadata, model=net.state_dict(), ema=ema, adam=opt.adam.state_dict(),
                 muon=opt.buffers, momentos=opt.moments, rng=torch.get_rng_state())
    if next(net.parameters()).is_cuda:
        state["cuda_rng"] = torch.cuda.get_rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_state(path, net, opt, cfg, arm, fork=False):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    expected = "prefijo" if fork else arm
    if state["config"] != cfg or state["variante"] != expected:
        raise ValueError("Estado incompatible. Comprueba código, versiones, equipo, semilla, microlote y variante.")
    if fork and (arm not in p.ARMS or state["paso"] != p.FORK):
        raise ValueError("Se necesita el estado de entrenamiento del prefijo al 50 %")
    if not 0 < state["paso"] <= (p.FORK if expected == "prefijo" else p.STEPS):
        raise ValueError("Paso de reanudación incorrecto")
    net.load_state_dict(state.pop("model"))
    device = next(net.parameters()).device
    ema = {k: v.to(device) for k,v in state.pop("ema").items()}
    opt.adam.load_state_dict(state.pop("adam"))
    for dest, key in ((opt.buffers, "muon"), (opt.moments, "momentos")):
        for dst, src in zip(dest, state.pop(key), strict=True):
            dst.copy_(src)
    torch.set_rng_state(state.pop("rng"))
    if device.type == "cuda":
        torch.cuda.set_rng_state(state.pop("cuda_rng"))
    return ema, state


def export(net, tok, ema, dest):
    """Publica localmente el directorio completo mediante un renombrado atómico."""
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / dest.name
        net.save_pretrained(folder, state_dict=ema, safe_serialization=True)
        tok.save_pretrained(folder)
        # Conserva la huella exacta incluso si tokenizers reordena el JSON al guardar.
        shutil.copyfile(p.TOKENIZER, folder / "tokenizer.json")
        folder.rename(dest)


def copy_prefix(prefix, out, hashes):
    required = {f"ck_{cut:03}" for step,cut in p.CUTS.items() if step <= p.FORK}
    if set(hashes) != required:
        raise ValueError("Faltan cortes del prefijo")
    for name in sorted(required):
        src, dst = prefix / name, out / name
        if digest(src / "model.safetensors") != hashes[name] or digest(src / "tokenizer.json") != p.TOKENIZER_SHA:
            raise ValueError(f"El corte compartido {name} cambió")
        if not dst.exists():
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                shutil.copytree(src, Path(tmp)/name)
                (Path(tmp)/name).rename(dst)
        if digest(dst / "model.safetensors") != hashes[name] or digest(dst / "tokenizer.json") != p.TOKENIZER_SHA:
            raise ValueError(f"El destino {name} no coincide con el prefijo")


def configure(net, arm, step):
    flags = p.switches(arm, step)
    net.config.copy_suffix = flags["sufijo"]
    net.config.value_mix = flags["mezcla"]
    return flags


def batch_loss(nll, langs, weights):
    if weights is None:
        return nll.mean()
    a, b = weights
    scale = torch.where(langs == 0, a, b)
    return (nll * scale[:, None]).mean()


def train_step(net, opt, ema, batch, langs, step, arm, micro):
    """La acumulación reproduce un lote global de 25 sin renormalizar cada trozo."""
    flags = configure(net, arm, step)
    net.zero_grad(set_to_none=True)
    device = next(net.parameters()).device
    langs = langs.to(device)
    total = torch.zeros((), device=device)
    unweighted = []
    for split, codes in zip(batch.split(micro), langs.split(micro), strict=True):
        x = split.to(device, dtype=torch.long, non_blocking=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            nll = net.losses(x[:, :-1], x[:, 1:], entropy=getattr(net, "entropy_fn", None))
            loss = batch_loss(nll, codes, flags["pesos"]) * (len(split) / len(batch))
        unweighted.append(nll.detach().mean(-1))
        loss.backward()
        total += loss.detach()
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    lr = opt.step(step - 1, p.STEPS, normuon=flags["normuon"])
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.values()), list(net.state_dict().values()), max(1/step, .005))
    return total, torch.cat(unweighted), grad, lr


def write_json(path, data):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(args, net, opt, tok, data, cfg, directory):
    arm, stop = args.variante, args.hasta
    out = directory / arm
    resume = out / "resume.pt"
    fork = arm != "prefijo" and not args.desde_cero
    recipe = dict(cfg, variante=arm, comparte_prefijo=fork, presupuesto_completo=p.budget(arm))
    recipe_path = out / "receta.json"
    if (out/"resumen.json").exists():
        raise FileExistsError(f"Ejecución terminada en {out}. Usa otro --grupo para repetirla.")
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError(f"Ha cambiado la receta en {out}. Usa otra semilla o grupo.")
    if resume.exists():
        ema, state = load_state(resume, net, opt, cfg, arm)
    elif fork:
        prefix = directory / "prefijo"
        if not (prefix/"resume.pt").is_file():
            raise ValueError("Ejecuta primero el prefijo al 50 % o usa --desde-cero")
        ema, state = load_state(prefix/"resume.pt", net, opt, cfg, arm, fork=True)
        state["variante"] = arm
        state["sha256_estado_comun"] = digest(prefix/"resume.pt")
        state["segundos_prefijo"] = state["segundos"]
        out.mkdir(parents=True, exist_ok=True)
        copy_prefix(prefix, out, state["huellas"])
    else:
        ema = {k: v.clone() for k,v in net.state_dict().items()}
        state = dict(config=cfg, variante=arm, paso=0, segundos=0., historial=[], huellas={},
                     segundos_prefijo=0., sha256_estado_comun=None, vram=0.)
    start, prev = state["paso"], state["segundos"]
    out.mkdir(parents=True, exist_ok=True)
    for name, sha in state["huellas"].items():
        if digest(out/name/"model.safetensors") != sha or digest(out/name/"tokenizer.json") != p.TOKENIZER_SHA:
            raise ValueError(f"Corte modificado en {out/name}")
    if stop < start:
        raise ValueError(f"--hasta no puede retroceder desde el paso {start}")
    write_json(recipe_path, recipe)
    history = state["historial"]
    # Una interrupción entre dos guardados puede dejar líneas sin su estado asociado.
    # El historial durable es el del propio resume.pt.
    log = out / "log.jsonl"
    log.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in history))
    if not args.sin_compilar:
        from .entropia import entropy
        net.entropy_fn = entropy
        for layer in net.layers:
            layer.compile(dynamic=False)
    tokens, langs = data
    device = next(net.parameters()).device
    t0 = time.monotonic()
    last, last_time = start, prev
    with log.open("a", buffering=1) as stream:
        for step in range(start+1, stop+1):
            sl = slice((step-1)*p.BATCH, step*p.BATCH)
            y, plain, grad, lr = train_step(net, opt, ema, tokens[sl], langs[sl], step, arm, args.micro)
            save = step % 500 == 0 or step in (40, p.FORK+40) or step in p.CUTS or step == stop
            if step <= 3 or step % 25 == 0 or save:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    state["vram"] = max(state["vram"], torch.cuda.max_memory_allocated() / 2**30)
                elapsed = prev + time.monotonic() - t0
                means = plain.cpu()
                by_lang = {l: means[langs[sl] == i].mean().item() for i,l in enumerate(LANGS)
                           if (langs[sl] == i).any()}
                record = dict(paso=step, tokens=step*p.BATCH*p.LENGTH, perdida=y.item(),
                              sin_ponderar=means.mean().item(), por_lengua=by_lang, grad=grad.item(),
                              lr=lr, segundos=elapsed, vram_gib=state["vram"],
                              tokens_por_s=round((step-last)*p.BATCH*p.LENGTH/(elapsed-last_time)),
                              **p.switches(arm, step))
                last, last_time = step, elapsed
                history.append(record)
                line = json.dumps(record, allow_nan=False)
                print(line, file=stream)
                print(line, flush=True)
            if step in p.CUTS:
                name = f"ck_{p.CUTS[step]:03d}"
                # Si el equipo se apagó tras exportar, conserva la exportación huérfana.
                if (out/name).exists():
                    (out/name).rename(out/f"incompleto-{name}-{time.time_ns()}")
                export(net, tok, ema, out/name)
                state["huellas"][name] = digest(out/name/"model.safetensors")
            if save:
                state.update(paso=step, segundos=prev+time.monotonic()-t0)
                save_state(resume, net, opt, ema, state)
    if stop == p.STEPS:
        elapsed = state["segundos"]
        summary = dict(cfg, **p.budget(arm), etapa="minigolfo", variante=arm, parcial=False,
                       sha256_estado_comun=state["sha256_estado_comun"], sha256_safetensors=state["huellas"],
                       segundos=elapsed, segundos_prefijo=state["segundos_prefijo"],
                       horas_gpu=elapsed/3600, tokens_por_s=round(p.BATCH*p.LENGTH*p.STEPS/elapsed),
                       vram_max_gb=state["vram"], gpus=1)
        write_json(out/"resumen.json", summary)
    print(f"{out} · paso {stop} de {p.STEPS}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variante", choices=("comprobar", "prefijo", *p.ARMS))
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--micro", type=int, choices=(1, 5, 25), default=25)
    parser.add_argument("--grupo", default="principal", help="Subcarpeta de resultados/gb10")
    parser.add_argument("--hasta", type=int, help="Paso absoluto de parada sin acortar el calendario")
    parser.add_argument("--sin-compilar", action="store_true")
    parser.add_argument("--desde-cero", action="store_true", help="Reproduce también la primera mitad de la variante")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.grupo):
        parser.error("Nombre de grupo inválido")
    if not 0 <= args.semilla < 2**63:
        parser.error("Semilla fuera de rango")
    if args.variante == "comprobar":
        return args
    if args.variante == "prefijo" and args.desde_cero:
        parser.error("El prefijo siempre parte de cero o de su propio estado")
    low = 1 if args.variante == "prefijo" or args.desde_cero else p.FORK+1
    high = p.FORK if args.variante == "prefijo" else p.STEPS
    if args.hasta is None:
        args.hasta = high
    if not low <= args.hasta <= high:
        parser.error(f"--hasta debe estar entre {low} y {high}")
    return args


def main():
    args = parse_args()
    tok = tokenizer()
    if args.variante == "comprobar":
        with torch.device("meta"):
            net = build_model()
            check_budget(net, Optim(net, p.BATCH))
        tokens, langs = read_data()
        print(f"Datos, tokenizador, modelo y presupuestos correctos. {len(tokens)} filas, {langs.bincount().tolist()}.")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Hace falta una GPU CUDA con BF16 para entrenar")
    p.RESULTS.mkdir(parents=True, exist_ok=True)
    with (p.RESULTS/".entrenamiento.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = signature(args, torch.cuda.get_device_name())
        data = read_data()
        torch.manual_seed(args.semilla)
        net = build_model().cuda().train()
        opt = Optim(net, p.BATCH)
        check_budget(net, opt)
        run(args, net, opt, tok, data, cfg, p.RESULTS / args.grupo / f"s{args.semilla}")


if __name__ == "__main__":
    main()
