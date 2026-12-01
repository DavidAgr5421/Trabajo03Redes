"""Convierte reporte/blog.md en docs/index.html (sitio estático para GitHub Pages).

Uso (desde la raíz del repositorio):
    python reporte/construir_blog.py

Qué hace:
  1. Lee reporte/blog.md (Markdown con LaTeX: $...$ y $$...$$).
  2. Convierte los pies de figura y de tabla en HTML (<figure>/<figcaption>) y enlaza cada mención
     "Figura N" / "Tabla N" con su ancla.
  3. Copia las imágenes referenciadas a docs/figuras/<modulo>/ (GitHub Pages solo sirve docs/),
     reescribe las rutas y reduce las imágenes de más de 1600 px de ancho.
  4. Protege el LaTeX con pymdownx.arithmatex (modo genérico) y lo renderiza en el navegador con MathJax 3.
  5. Escribe docs/index.html y docs/.nojekyll, y valida: imágenes existentes, figuras y tablas
     consecutivas y citadas, marcadores [PENDIENTE] restantes.

Dependencias: markdown, pymdown-extensions (ver requirements.txt) y pillow (opcional, para reducir imágenes).
"""
from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

import markdown

RAIZ = Path(__file__).resolve().parent.parent
FUENTE = RAIZ / "reporte" / "blog.md"
DOCS = RAIZ / "docs"
ANCHO_MAX = 1600
MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"

EXTENSIONES = ["tables", "toc", "fenced_code", "attr_list", "sane_lists", "pymdownx.arithmatex"]
CONFIG_EXT = {
    "pymdownx.arithmatex": {"generic": True},
    "toc": {"toc_depth": "2-3", "permalink": False},
}


def nuevo_md() -> markdown.Markdown:
    return markdown.Markdown(extensions=EXTENSIONES, extension_configs=CONFIG_EXT)


def inline(texto: str) -> str:
    """Renderiza un fragmento Markdown en línea (sin el <p> exterior)."""
    h = nuevo_md().convert(texto).strip()
    return re.sub(r"^<p>(.*)</p>$", r"\1", h, flags=re.S)


def copiar_imagen(origen: Path, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        with Image.open(origen) as im:
            if im.width > ANCHO_MAX:
                alto = round(im.height * ANCHO_MAX / im.width)
                im = im.resize((ANCHO_MAX, alto), Image.LANCZOS)
                im.save(destino, optimize=True)
                if destino.stat().st_size >= origen.stat().st_size:
                    shutil.copyfile(origen, destino)
                return
    except Exception as exc:  # sin pillow o imagen no estándar: copia directa
        print(f"  aviso: no se pudo reducir {origen.name}: {exc}")
    shutil.copyfile(origen, destino)


def main() -> int:
    if not FUENTE.exists():
        print(f"No existe {FUENTE}")
        return 1
    texto = FUENTE.read_text(encoding="utf-8")
    errores: list[str] = []

    # --- 1. Figuras: copiar imágenes y reescribir rutas -------------------------------------
    carpeta_fig = DOCS / "figuras"
    if carpeta_fig.exists():
        shutil.rmtree(carpeta_fig)
    copiadas: dict[str, str] = {}

    def ruta_destino(origen_rel: str) -> str:
        if origen_rel in copiadas:
            return copiadas[origen_rel]
        origen = (FUENTE.parent / origen_rel).resolve()
        if not origen.exists():
            errores.append(f"imagen inexistente: {origen_rel}")
            return origen_rel
        try:
            rel = origen.relative_to(RAIZ)
            modulo = rel.parts[0]
        except ValueError:
            modulo = "otros"
        rel_dest = f"figuras/{modulo}/{origen.name}"
        copiar_imagen(origen, DOCS / rel_dest)
        copiadas[origen_rel] = rel_dest
        return rel_dest

    # --- 2. Pies de figura/tabla y enlaces ------------------------------------------------
    pat_fig = re.compile(r"!\[(.*?)\]\((.*?)\)\n\n\*\*Figura (\d+)\.\*\* (.*?)(?=\n\n)", re.S)
    pat_tab = re.compile(r"^\*\*Tabla (\d+)\.\*\* (.*)$", re.M)

    figuras = [(int(m.group(3))) for m in pat_fig.finditer(texto)]
    tablas = [int(m.group(1)) for m in pat_tab.finditer(texto)]
    if figuras != list(range(1, len(figuras) + 1)):
        errores.append(f"figuras no consecutivas: {figuras}")
    if tablas != list(range(1, len(tablas) + 1)):
        errores.append(f"tablas no consecutivas: {tablas}")

    # Protege el inicio de cada pie para que no se enlace a sí mismo.
    texto = re.sub(r"\*\*(Figura|Tabla) (\d+)\.\*\* ", lambda m: f"@@PIE:{m.group(1)}:{m.group(2)}@@", texto)
    # Enlaza las menciones en el texto (se omiten los bloques de código).
    partes = re.split(r"(```.*?```|`[^`\n]*`)", texto, flags=re.S)
    for i in range(0, len(partes), 2):
        partes[i] = re.sub(
            r"\b(Figura|Tabla) (\d+)\b",
            lambda m: f"[{m.group(1)} {m.group(2)}](#{'fig' if m.group(1) == 'Figura' else 'tab'}-{m.group(2)})",
            partes[i],
        )
    texto = "".join(partes)

    pat_fig2 = re.compile(r"!\[(.*?)\]\((.*?)\)\n\n@@PIE:Figura:(\d+)@@(.*?)(?=\n\n)", re.S)

    def hacer_figura(m: re.Match) -> str:
        alt, ruta, n, cuerpo = m.group(1), m.group(2), m.group(3), m.group(4)
        destino = ruta_destino(ruta)
        cuerpo_html = inline(cuerpo)
        return (
            f'<figure id="fig-{n}"><img src="{html.escape(destino)}" alt="{html.escape(alt)}" loading="lazy">'
            f"<figcaption><strong>Figura {n}.</strong> {cuerpo_html}</figcaption></figure>"
        )

    texto = pat_fig2.sub(hacer_figura, texto)

    def hacer_tabla(m: re.Match) -> str:
        n, cuerpo = m.group(1), m.group(2)
        return f'<p class="tabla-titulo" id="tab-{n}"><strong>Tabla {n}.</strong> {inline(cuerpo)}</p>'

    texto = re.sub(r"^@@PIE:Tabla:(\d+)@@(.*)$", hacer_tabla, texto, flags=re.M)
    if "@@PIE" in texto:
        errores.append("quedaron pies sin convertir")
    # imágenes sueltas (sin pie) no se admiten: figuras huérfanas
    if re.search(r"!\[[^\]]*\]\([^)]*\)", texto):
        errores.append("hay imágenes sin pie numerado")

    # --- 3. Markdown -> HTML ------------------------------------------------------------
    md = nuevo_md()
    cuerpo = md.convert(texto)
    toc_tokens = md.toc_tokens

    cuerpo = re.sub(r"<table>", '<div class="tabla-wrap"><table>', cuerpo)
    cuerpo = cuerpo.replace("</table>", "</table></div>")
    cuerpo = re.sub(r"(\[PENDIENTE[^\]]*\])", r'<mark class="pendiente">\1</mark>', cuerpo)
    # el título (h1) va en la cabecera
    m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", cuerpo, re.S)
    titulo = re.sub(r"<[^>]+>", "", m_h1.group(1)) if m_h1 else "Reporte técnico"

    def lista_toc(tokens) -> str:
        if not tokens:
            return ""
        s = "<ul>"
        for t in tokens:
            if t["level"] == 1:
                s += lista_toc(t["children"])
                continue
            s += f'<li><a href="#{t["id"]}">{html.escape(t["name"])}</a>'
            if t["children"]:
                s += lista_toc(t["children"])
            s += "</li>"
        return s + "</ul>"

    toc_html = lista_toc(toc_tokens)

    # --- 4. Validaciones ----------------------------------------------------------------
    for n in figuras:
        if not re.search(rf'href="#fig-{n}"', cuerpo):
            errores.append(f"Figura {n} no se cita en el texto")
    for n in tablas:
        if not re.search(rf'href="#tab-{n}"', cuerpo):
            errores.append(f"Tabla {n} no se cita en el texto")
    # la primera mención debe preceder al pie
    for etq, ids, patron in (("Figura", figuras, "fig"), ("Tabla", tablas, "tab")):
        for n in ids:
            pos_pie = cuerpo.find(f'id="{patron}-{n}"')
            pos_ref = cuerpo.find(f'href="#{patron}-{n}"')
            if pos_ref == -1 or pos_ref > pos_pie:
                errores.append(f"{etq} {n} se cita después de aparecer")
    for m in re.finditer(r'<img src="([^"]+)"', cuerpo):
        if not (DOCS / m.group(1)).exists():
            errores.append(f"imagen rota: {m.group(1)}")
    pendientes = re.findall(r'<mark class="pendiente">', cuerpo)

    # --- 5. Página ----------------------------------------------------------------------
    pagina = PLANTILLA.format(titulo=html.escape(titulo), toc=toc_html, cuerpo=cuerpo, mathjax=MATHJAX, css=CSS)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(pagina, encoding="utf-8", newline="\n")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    tam = sum(f.stat().st_size for f in DOCS.rglob("*") if f.is_file())
    print(f"docs/index.html escrito. Figuras: {len(figuras)}, tablas: {len(tablas)}, imágenes copiadas: {len(copiadas)}.")
    print(f"Marcadores [PENDIENTE]: {len(pendientes)}. Tamaño de docs/: {tam / 1e6:.1f} MB.")
    if errores:
        print("PROBLEMAS:")
        for e in errores:
            print("  -", e)
        return 1
    print("Validación correcta: sin imágenes rotas; figuras y tablas numeradas y citadas antes de aparecer.")
    return 0


CSS = """
:root{--texto:#1d2733;--suave:#5b6877;--borde:#cfd6de;--acento:#0b5cad;--fondo:#ffffff;--tabla:#f3f6f9}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;font:17px/1.65 Georgia,'Times New Roman',serif;color:var(--texto);background:var(--fondo)}
header.portada{border-bottom:1px solid var(--borde);background:#f7f9fb;padding:28px 20px}
header.portada .interior{max-width:800px;margin:0 auto}
header.portada p{margin:0;font:14px/1.4 system-ui,sans-serif;color:var(--suave)}
.layout{display:flex;justify-content:center;gap:40px;padding:0 20px}
nav.toc{display:none}
main{max-width:800px;width:100%;padding:20px 0 80px}
main h1{font:700 30px/1.25 system-ui,sans-serif;margin:.4em 0 .3em}
main h2{font:700 25px/1.3 system-ui,sans-serif;margin:2em 0 .6em;padding-top:.4em;border-top:1px solid var(--borde)}
main h3{font:700 20px/1.3 system-ui,sans-serif;margin:1.6em 0 .4em}
main h4{font:700 17px/1.3 system-ui,sans-serif;margin:1.4em 0 .3em}
a{color:var(--acento)}
code{font:14px Consolas,monospace;background:var(--tabla);padding:1px 4px;border-radius:3px;word-break:break-word}
pre{background:var(--tabla);padding:12px;overflow:auto}
blockquote{margin:1em 0;padding:.4em 1em;border-left:4px solid var(--acento);background:var(--tabla)}
.tabla-wrap{overflow-x:auto;margin:.4em 0 1.2em}
table{border-collapse:collapse;font:14px/1.4 system-ui,sans-serif;min-width:60%}
th,td{border:1px solid var(--borde);padding:6px 9px;text-align:left;vertical-align:top}
th{background:var(--tabla)}
.tabla-titulo{font:14px/1.45 system-ui,sans-serif;margin:1.4em 0 .3em}
figure{margin:1.6em 0;text-align:center}
figure img{max-width:100%;height:auto;border:1px solid var(--borde)}
figcaption{font:14px/1.45 system-ui,sans-serif;color:var(--suave);margin-top:.5em;text-align:left}
mark.pendiente{background:#fff0a8;color:#6b4e00;padding:0 3px;border-radius:3px}
.arithmatex{overflow-x:auto;overflow-y:hidden;max-width:100%}
mjx-container[display="true"]{overflow-x:auto;overflow-y:hidden;max-width:100%}
details.toc-movil{max-width:800px;margin:0 auto 10px;font:15px system-ui,sans-serif}
nav.toc ul,details.toc-movil ul{list-style:none;padding-left:14px}
nav.toc>ul,details.toc-movil>ul{padding-left:0}
nav.toc a,details.toc-movil a{text-decoration:none}
footer{border-top:1px solid var(--borde);padding:18px 20px;font:14px system-ui,sans-serif;color:var(--suave);text-align:center}
@media(min-width:1180px){
  nav.toc{display:block;position:sticky;top:16px;align-self:flex-start;width:250px;max-height:92vh;overflow:auto;font:13px/1.4 system-ui,sans-serif;padding-top:20px}
  details.toc-movil{display:none}
}
@media print{nav.toc,details.toc-movil{display:none}}
"""

PLANTILLA = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{titulo}</title>
<script>
window.MathJax = {{
  tex: {{inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']], processEscapes: true, tags: 'none'}},
  options: {{skipHtmlTags: ['script','noscript','style','textarea','pre','code']}}
}};
</script>
<script async src="{mathjax}"></script>
<style>{css}</style>
</head>
<body>
<header class="portada"><div class="interior"><p>Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, Facultad de Minas · 2026-02</p></div></header>
<div class="layout">
<nav class="toc" aria-label="Contenido"><strong>Contenido</strong>{toc}</nav>
<main>
<details class="toc-movil"><summary>Contenido</summary>{toc}</details>
{cuerpo}
</main>
</div>
<footer>Reporte técnico del Trabajo 3 · <a href="https://github.com/DavidAgr5421/Trabajo03Redes">Repositorio</a></footer>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
