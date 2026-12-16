import argparse
import os
import re
from pathlib import Path

CORPUS_ROOT = Path(__file__).resolve().parents[2]


def procesar_condor(nombre_archivo: str, out_dir: str):
    with open(nombre_archivo, "r", encoding="utf-8") as f:
        lineas = f.readlines()

    patron = re.compile(r"^(第[\d一二三四五六七八九十百千万零]+回)")
    patron_en = re.compile(r"^Chapter\s+\d+", re.IGNORECASE)

    os.makedirs(out_dir, exist_ok=True)

    contenido = []
    contador = 0  # Inicializamos en 0; así el primer capítulo se numerará como 1
    anterior_titulo = None

    for linea in lineas:
        linea_stripped = linea.strip()
        match = patron.match(linea_stripped)

        if patron_en.match(linea_stripped):
            continue

        if match:
            titulo_actual = match.group(1)

            if titulo_actual != anterior_titulo:
                if contenido:
                    nombre_archivo_salida = os.path.join(out_dir, f"{contador}ch.txt")
                    with open(nombre_archivo_salida, "w", encoding="utf-8") as f_out:
                        f_out.write("".join(contenido))
                contador += 1
                contenido = [linea]
                anterior_titulo = titulo_actual
            else:
                continue  # línea duplicada, ignoramos
        else:
            if contenido:
                contenido.append(linea)

    if contenido:
        nombre_archivo_salida = os.path.join(out_dir, f"{contador}ch.txt")
        with open(nombre_archivo_salida, "w", encoding="utf-8") as f_out:
            f_out.write("".join(contenido))

    print(f"{nombre_archivo} -> {contador} capítulos extraídos")


def procesar_guzhenren(nombre_archivo: str, out_dir: str):
    with open(nombre_archivo, "r", encoding="utf-8") as f:
        lineas = f.readlines()

    patron = re.compile(r"^第[\d一二三四五六七八九十百千万零]+[章节](?:[:：\s])")

    os.makedirs(out_dir, exist_ok=True)

    contenido = []
    contador = 0  # Inicializamos en 0; así el primer capítulo se numerará como 1
    anterior_titulo = None

    for linea in lineas:
        linea_stripped = linea.strip()
        match = patron.match(linea_stripped)

        if match:
            titulo_actual = match.group(0)

            if titulo_actual != anterior_titulo:
                if contenido:
                    nombre_archivo_salida = os.path.join(out_dir, f"{contador}ch.txt")
                    with open(nombre_archivo_salida, "w", encoding="utf-8") as f_out:
                        f_out.write("".join(contenido))
                contador += 1
                contenido = [linea]
                anterior_titulo = titulo_actual
            else:
                continue  # línea duplicada, ignoramos
        else:
            if contenido:
                contenido.append(linea)

    if contenido:
        nombre_archivo_salida = os.path.join(out_dir, f"{contador}ch.txt")
        with open(nombre_archivo_salida, "w", encoding="utf-8") as f_out:
            f_out.write("".join(contenido))

    print(f"{nombre_archivo} -> {contador} capítulos extraídos")


def procesar_awe(nombre_archivo: str, out_dir: str):
    with open(nombre_archivo, "r", encoding="utf-8") as f:
        lineas = f.readlines()

    # Detecta encabezados de capítulo tipo: 第1章 标题
    patron = re.compile(r"^(第[\d一二三四五六七八九十百千万零]+[章节])(?:\s|[:：]|$)")

    os.makedirs(out_dir, exist_ok=True)

    contenido = []
    contador = 0
    anterior_titulo = None

    for linea in lineas:
        linea_stripped = linea.strip()
        match = patron.match(linea_stripped)

        if match:
            titulo_actual = match.group(1)

            if titulo_actual != anterior_titulo:
                if contenido:
                    nombre_archivo_salida = os.path.join(out_dir, f"{contador}ch.txt")
                    with open(nombre_archivo_salida, "w", encoding="utf-8") as f_out:
                        f_out.write("".join(contenido))
                contador += 1
                contenido = [titulo_actual + "\n"]
                anterior_titulo = titulo_actual
            else:
                continue  # línea duplicada
        else:
            if contenido:
                contenido.append(linea)

    if contenido:
        nombre_archivo_salida = os.path.join(out_dir, f"{contador}ch.txt")
        with open(nombre_archivo_salida, "w", encoding="utf-8") as f_out:
            f_out.write("".join(contenido))

    print(f"{nombre_archivo} -> {contador} capítulos extraídos")


def main():
    parser = argparse.ArgumentParser(
        description="Procesar novelas en chino y dividir por capítulos"
    )
    parser.add_argument(
        "--novela",
        choices=["condor", "gu", "awe"],
        required=True,
        help="Nombre de la novela a procesar",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Nombre del archivo dentro de data/<novela>/raw/",
    )
    parser.add_argument(
        "--outname",
        default="segmented/chapter",
        help="Nombre de la subcarpeta de salida dentro de data/<novela>/",
    )
    args = parser.parse_args()

    # Ejemplo: python wuxia_corpus/src/preprocessing/chinese.py --novela awe --input awe_ch.txt --outname segmented/chapter
    input_file = str(CORPUS_ROOT / "data" / args.novela / "raw" / args.input)
    out_dir = str(CORPUS_ROOT / "data" / args.novela / args.outname)

    handlers = {
        "awe": procesar_awe,
        "condor": procesar_condor,
        "gu": procesar_guzhenren,
    }
    handlers[args.novela](input_file, out_dir)


if __name__ == "__main__":
    main()

