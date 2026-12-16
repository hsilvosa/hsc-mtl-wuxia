"""Extract and clean chapter-structured text from PDF files."""

import argparse
import re
from pathlib import Path
from typing import Optional, Sequence

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - legacy fallback
    from PyPDF2 import PdfReader


def detectar_titulo_y_limpieza(
    texto: str,
    ignore_patterns: Optional[Sequence[str]] = None,
) -> str:
    """Detect chapter headings and clean extracted PDF lines.

    Args:
        texto: Raw text extracted from PDF pages.
        ignore_patterns: Optional sequence of regular expression patterns;
            any line matching one of these patterns is skipped (useful for
            stripping recurring headers, footers, or page numbers).
    """
    compiled_ignores = [
        re.compile(pat, re.IGNORECASE) for pat in (ignore_patterns or ())
    ]
    lineas = texto.split("\n")
    resultado = ""
    buffer_titulo = ""
    recolectando_titulo = False

    for linea in lineas:
        linea = linea.strip()

        # Ignorar líneas vacías o patrones configurables de encabezado/pie
        if not linea or any(pat.search(linea) for pat in compiled_ignores):
            continue

        # Si detectamos inicio de capítulo
        if re.match(r"^Chapter\s+\d+\s*:", linea, re.IGNORECASE):
            if buffer_titulo:
                resultado += "\n\n" + buffer_titulo.strip() + "\n\n"
                buffer_titulo = ""
            buffer_titulo = linea
            recolectando_titulo = True
            continue

        # Si estamos recolectando líneas extra del título
        if recolectando_titulo:
            if re.match(r"^[A-Z][\w\s,\-]+$", linea) and len(linea.split()) <= 10:
                buffer_titulo += " " + linea
                continue
            else:
                resultado += "\n\n" + buffer_titulo.strip() + "\n\n"
                buffer_titulo = ""
                recolectando_titulo = False

        # Reconstruir frases
        if resultado and not resultado.endswith(("\n\n", ".", "!", "?", ":", '"')):
            resultado += " " + linea
        else:
            resultado += linea + "\n"

    if buffer_titulo:
        resultado += "\n\n" + buffer_titulo.strip() + "\n\n"

    return re.sub(r"[ \t]+", " ", resultado.strip())


def pdf_a_txt_con_titulos(
    ruta_pdf: str,
    ruta_txt: str,
    ignore_patterns: Optional[Sequence[str]] = None,
) -> None:
    """Convert a PDF file to cleaned UTF-8 plain text with chapter titles."""
    pdf_path = Path(ruta_pdf)
    txt_path = Path(ruta_txt)
    txt_path.parent.mkdir(parents=True, exist_ok=True)

    with pdf_path.open("rb") as archivo_pdf:
        lector = PdfReader(archivo_pdf)
        partes = []
        for pagina in lector.pages:
            texto = pagina.extract_text()
            if texto:
                partes.append(texto)

    texto_total = "\n".join(partes)
    texto_limpio = detectar_titulo_y_limpieza(
        texto_total, ignore_patterns=ignore_patterns
    )

    with txt_path.open("w", encoding="utf-8") as archivo_txt:
        archivo_txt.write(texto_limpio)

    print(f"Conversión completada. Archivo guardado en: {txt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extraer texto limpio con títulos de capítulos desde un PDF."
    )
    parser.add_argument(
        "--input", required=True, help="Ruta al archivo PDF de entrada."
    )
    parser.add_argument(
        "--output", required=True, help="Ruta al archivo TXT de salida."
    )
    parser.add_argument(
        "--ignore-pattern",
        action="append",
        default=[],
        help="Patrón regex de líneas a omitir (encabezados/pies). Repetible.",
    )
    args = parser.parse_args()
    pdf_a_txt_con_titulos(
        args.input,
        args.output,
        ignore_patterns=args.ignore_pattern or None,
    )


if __name__ == "__main__":
    main()
