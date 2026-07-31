#!/usr/bin/env python3
"""Exemplo de treinamento do tinercpp a partir de Python.

O tinercpp ainda não expõe bindings Python. A integração recomendada é executar
o CLI ``tiner-train`` com ``subprocess`` e tratar o prefixo ``.tnm/.tok`` como o
artefato do modelo.

Exemplos:

    # Treino pequeno para validar o pipeline
    python sample_train.py data/corpus.txt --size nano --steps 200

    # Usar o backend ROCm já compilado
    python sample_train.py data/train_v4.txt \
        --executable build-rocm/tiner-train.exe \
        --rocm-path "C:/Program Files/AMD/ROCm/6.4" \
        --size base --precision fp16 --vocab 8000 \
        --seq 512 --batch 8 --steps 3500 \
        --out build/python-v4

    # Mostrar o comando sem iniciar o treinamento
    python sample_train.py data/corpus.txt --dry-run

Importante: no estado atual do projeto, ``--init`` faz warm start dos pesos e do
tokenizador. Ele não restaura Adam, etapa, agenda de learning rate ou RNG.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent


def executable_candidates() -> Iterable[Path]:
    """Retorna os locais de build mais comuns, em ordem de preferência."""
    name = "tiner-train.exe" if os.name == "nt" else "tiner-train"
    yield ROOT / "build" / name
    yield ROOT / "build" / "Release" / name
    yield ROOT / "build-cuda" / "Release" / name
    yield ROOT / "build-rocm" / name


def find_executable(explicit: str | None) -> Path:
    """Localiza tiner-train por argumento, PATH ou diretórios do projeto."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"executável não encontrado: {path}")

    from_path = shutil.which("tiner-train")
    if from_path:
        return Path(from_path).resolve()

    for path in executable_candidates():
        if path.is_file():
            return path.resolve()

    searched = "\n  ".join(str(path) for path in executable_candidates())
    raise FileNotFoundError(
        "tiner-train não foi encontrado. Compile o projeto ou informe "
        f"--executable. Locais verificados:\n  {searched}"
    )


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("o valor deve ser maior que zero")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("o valor deve ser maior que zero")
    return number


def project_path(value: str) -> Path:
    """Resolve caminhos relativos a partir da raiz do projeto."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treina um modelo tinercpp usando o CLI tiner-train.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "corpus",
        nargs="?",
        default="data/corpus.txt",
        help="corpus UTF-8 usado no treinamento",
    )
    parser.add_argument(
        "--out",
        default="build/python-sample/model",
        help="prefixo dos arquivos de saída .tnm e .tok",
    )
    parser.add_argument(
        "--executable",
        help="caminho de tiner-train; se omitido, o script tenta localizá-lo",
    )
    parser.add_argument(
        "--size",
        choices=("nano", "tiny", "small", "base", "large", "xl", "xl15"),
        default="nano",
        help="preset de arquitetura",
    )
    parser.add_argument("--vocab", type=positive_int, default=512)
    parser.add_argument("--seq", type=positive_int, default=64)
    parser.add_argument("--batch", type=positive_int, default=16)
    parser.add_argument(
        "--microbatch",
        type=int,
        default=0,
        help="sequências simultâneas na GPU; zero escolhe automaticamente",
    )
    parser.add_argument("--log-every", type=positive_int, default=10)
    parser.add_argument("--steps", type=positive_int, default=200)
    parser.add_argument("--lr", type=positive_float, default=3e-4)
    parser.add_argument(
        "--max-bytes",
        type=positive_int,
        default=4 * 1024 * 1024,
        help="quantidade máxima de bytes lida do corpus",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "fp16w"),
        default="fp32",
        help="precisão; fp16w usa pesos FP16, gradientes FP32 e Adam8",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="intervalo de checkpoint; zero desabilita checkpoints periódicos",
    )
    parser.add_argument(
        "--tokenizer",
        help="arquivo .tok existente; se omitido, o BPE é treinado no corpus",
    )
    parser.add_argument(
        "--init",
        help="prefixo .tnm/.tok para warm start; não restaura o otimizador",
    )
    parser.add_argument(
        "--rocm-path",
        help="diretório do ROCm; adiciona sua pasta bin ao PATH e define HIP_PATH",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="valida os argumentos e imprime o comando sem executá-lo",
    )
    return parser


def build_command(args: argparse.Namespace, executable: Path) -> list[str]:
    corpus = project_path(args.corpus)
    output = project_path(args.out)

    command = [
        str(executable),
        str(corpus),
        "--out",
        str(output),
        "--size",
        args.size,
        "--vocab",
        str(args.vocab),
        "--seq",
        str(args.seq),
        "--batch",
        str(args.batch),
        "--microbatch",
        str(args.microbatch),
        "--log-every",
        str(args.log_every),
        "--steps",
        str(args.steps),
        "--lr",
        str(args.lr),
        "--max-bytes",
        str(args.max_bytes),
        "--precision",
        args.precision,
    ]

    if args.save_every > 0:
        command.extend(("--save-every", str(args.save_every)))
    if args.tokenizer:
        command.extend(("--tok", str(project_path(args.tokenizer))))
    if args.init:
        command.extend(("--init", str(project_path(args.init))))

    return command


def prepare_environment(rocm_path: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if not rocm_path:
        return env

    root = project_path(rocm_path)
    bin_dir = root / "bin"
    if not bin_dir.is_dir():
        raise FileNotFoundError(f"pasta bin do ROCm não encontrada: {bin_dir}")

    env["HIP_PATH"] = str(root)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    return env


def printable_command(command: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def write_run_manifest(
    output_prefix: Path,
    command: list[str],
    args: argparse.Namespace,
    returncode: int | None,
) -> Path:
    """Registra a receita usada; este arquivo não é lido pelo runtime C."""
    path = Path(str(output_prefix) + ".run.json")
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "command": command,
        "configuration": {
            "size": args.size,
            "vocab": args.vocab,
            "seq": args.seq,
            "batch": args.batch,
            "microbatch": args.microbatch,
            "log_every": args.log_every,
            "steps": args.steps,
            "learning_rate": args.lr,
            "max_bytes": args.max_bytes,
            "precision": args.precision,
            "save_every": args.save_every,
            "warm_start": args.init,
            "tokenizer": args.tokenizer,
        },
        "returncode": returncode,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()

    if args.save_every < 0:
        parser.error("--save-every não pode ser negativo")
    if args.microbatch < 0:
        parser.error("--microbatch não pode ser negativo")
    if args.tokenizer and args.init:
        parser.error("--tokenizer e --init são mutuamente exclusivos")

    corpus = project_path(args.corpus)
    if not corpus.is_file():
        parser.error(f"corpus não encontrado: {corpus}")

    try:
        executable = find_executable(args.executable)
        environment = prepare_environment(args.rocm_path)
    except FileNotFoundError as error:
        parser.error(str(error))

    output = project_path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = build_command(args, executable)

    print("tinercpp — exemplo de treinamento via Python")
    print(f"Projeto:    {ROOT}")
    print(f"Corpus:     {corpus}")
    print(f"Executável: {executable}")
    print(f"Saída:      {output}.tnm / {output}.tok")
    print(f"Comando:    {printable_command(command)}")

    if args.dry_run:
        print("Dry-run concluído; o treinamento não foi iniciado.")
        return 0

    manifest = write_run_manifest(output, command, args, returncode=None)
    print(f"Manifesto:  {manifest}")
    print("-" * 72, flush=True)

    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            check=False,
        )
    except KeyboardInterrupt:
        print("\nTreinamento interrompido pelo usuário.", file=sys.stderr)
        return 130

    write_run_manifest(output, command, args, returncode=completed.returncode)
    if completed.returncode != 0:
        print(
            f"tiner-train terminou com código {completed.returncode}.",
            file=sys.stderr,
        )
        return completed.returncode

    model_path = Path(str(output) + ".tnm")
    tokenizer_path = Path(str(output) + ".tok")
    if not model_path.is_file() or not tokenizer_path.is_file():
        print(
            "O processo terminou sem produzir os arquivos .tnm/.tok esperados.",
            file=sys.stderr,
        )
        return 1

    print("-" * 72)
    print("Treinamento concluído.")
    print(f"Modelo:     {model_path}")
    print(f"Tokenizer:  {tokenizer_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
