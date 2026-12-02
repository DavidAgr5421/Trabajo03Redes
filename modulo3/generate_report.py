from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import pandas as pd
from weasyprint import HTML

from src.config import add_config_arguments, config_from_args


def image_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dataframe_table(frame: pd.DataFrame, table_id: str = "") -> str:
    return frame.to_html(
        index=False,
        border=0,
        classes="data-table",
        table_id=table_id,
        escape=True,
        justify="left",
    )


def figure_html(figures_dir: Path, name: str, number: int, title: str, source: str) -> str:
    path = figures_dir / f"{name}.png"
    if not path.exists():
        return f'<p class="missing"><strong>Figura {number} no disponible:</strong> falta {name}.png.</p>'
    return (
        f'<figure id="fig-{number}">'
        f'<img src="{image_data_uri(path)}" alt="{html.escape(title)}">'
        f'<figcaption><strong>Figura {number}. {html.escape(title)}.</strong> '
        f'Fuente: {html.escape(source)}.</figcaption>'
        "</figure>"
    )


def table_numbered(table_id: str, number: int, title: str, table_html: str, source: str) -> str:
    return (
        f'<table-container id="{table_id}"><p class="table-title">'
        f'<strong>Tabla {number}. {html.escape(title)}.</strong></p>'
        f"{table_html}"
        f'<p class="table-source">Fuente: {html.escape(source)}.</p></table-container>'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera el reporte HTML/PDF a partir de results/")
    add_config_arguments(parser)
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    config = config_from_args(project_dir, args)
    results_dir = project_dir / config["paths"]["results"]
    metrics_dir = results_dir / "metrics"
    figures_dir = results_dir / "figures"
    reports_dir = project_dir / config["paths"]["reports"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    diagnosis = load_json(metrics_dir / "dataset_diagnosis.json")
    model_comparison = load_json(metrics_dir / "model_comparison.json")
    catalog = load_json(metrics_dir / "catalog_metrics.json")
    cold = load_json(metrics_dir / "cold_start_comparison.json")
    marketing = load_json(metrics_dir / "marketing_scenario.json")
    partition = load_json(metrics_dir / "partition_verification.json")
    neural_info = load_json(metrics_dir / "neural_model_info.json")
    hyper = load_json(metrics_dir / "hyperparameter_search.json")
    profiles = load_json(results_dir / "recommendations" / "five_user_profiles.json")
    seed_result = load_json(metrics_dir / "neural_seed_experiment.json")

    model_rows = []
    for model_name, by_k in model_comparison.items():
        row = {"Modelo": model_name}
        for k in (5, 10, 20):
            values = by_k[str(k)]
            row[f"P@{k}"] = format_float(values["precision"])
            row[f"R@{k}"] = format_float(values["recall"])
            row[f"NDCG@{k}"] = format_float(values["ndcg"])
        model_rows.append(row)
    model_table = dataframe_table(pd.DataFrame(model_rows))

    catalog_rows = [{
        "Modelo": name,
        "Cobertura": format_float(values["catalog_coverage"]),
        "Top-10 share": format_float(values["top10_destination_share"]),
        "Gini": format_float(values["gini"]),
        "Destinos únicos": values["unique_destinations_recommended"],
    } for name, values in catalog.items()]
    catalog_table = dataframe_table(pd.DataFrame(catalog_rows))

    hyper_rows = []
    for record in hyper["records"]:
        hyper_rows.append({
            "Embedding": record["embedding_dim"],
            "Capa oculta": record["hidden_dim"],
            "Learning rate": record["learning_rate"],
            "Weight decay": record["weight_decay"],
            "Batch": record["batch_size"],
            "Época": record["best_epoch"],
            "Validation loss": format_float(record["validation_loss"], 6),
            "Parámetros": record["trainable_parameters"],
        })
    hyper_table = dataframe_table(pd.DataFrame(hyper_rows))

    summary = seed_result["summary"]
    seed_rows = []
    for k in (5, 10, 20):
        for metric in ("precision", "recall", "ndcg"):
            values = summary[f"K{k}"][metric]
            seed_rows.append({
                "Métrica": f"{metric.upper()}@{k}",
                "Media": format_float(values["mean"]),
                "Desv.": format_float(values["std"]),
                "Mediana": format_float(values["median"]),
                "Mínimo": format_float(values["min"]),
                "Máximo": format_float(values["max"]),
            })
    seed_table = dataframe_table(pd.DataFrame(seed_rows))

    user_rows = []
    for profile in profiles["users"]:
        user_id = profile["user_id"]
        profile_info = profile["profile"]
        history = ", ".join(
            f"{item['Name']} ({item['rating']:.0f}, {item['Type']})"
            for item in profile["history"][:3]
        )
        top_by_model = {}
        for model_name, ranking in profile["recommendations"].items():
            top_by_model[model_name] = ", ".join(
                f"{item['Name']} [{item['score']:.4f}]"
                for item in ranking[:3]
            )
        user_rows.append({
            "Usuario": user_id,
            "Perfil": f"{profile_info['Preferences']}; {profile_info['Gender']}; "
                      f"{profile_info['NumberOfAdults']} adultos, "
                      f"{profile_info['NumberOfChildren']} niños",
            "Historial observado": history,
            "Popularidad": top_by_model["Popularity"],
            "Item-KNN": top_by_model["ItemKNN"],
            "SVD": top_by_model["MatrixFactorization"],
            "Content-NCF": top_by_model["ContentNCF"],
        })
    five_users_table = dataframe_table(pd.DataFrame(user_rows))

    profile_sections = []
    for profile in profiles["users"]:
        profile_info = profile["profile"]
        history_text = "; ".join(
            f"{item['Name']} ({item['Type']}, rating {item['rating']:.0f})"
            for item in profile["history"]
        )
        ncf_top = profile["recommendations"]["ContentNCF"][:3]
        ncf_text = ", ".join(
            f"{item['Name']} ({item['score']:.4f})"
            for item in ncf_top
        )
        common = set(
            item["Name"] for item in ncf_top
        )
        profile_sections.append(
            f'<article class="case-card">'
            f'<h3>Usuario {profile["user_id"]}</h3>'
            f'<p><strong>Perfil disponible:</strong> preferencias '
            f'{html.escape(profile_info["Preferences"])}; género '
            f'{html.escape(profile_info["Gender"])}; '
            f'{profile_info["NumberOfAdults"]} adultos y '
            f'{profile_info["NumberOfChildren"]} niños.</p>'
            f'<p><strong>Historial observado:</strong> {html.escape(history_text or "Sin interacciones registradas")}.</p>'
            f'<p><strong>Top-3 de Content-NCF:</strong> {html.escape(ncf_text)}.</p>'
            f'<p><strong>Evidencia y limitación:</strong> los nombres coinciden con '
            f'variables disponibles de preferencias o tipo de destino en varios casos, '
            f'pero esta coincidencia no demuestra preferencia real. Los scores son '
            f'scores de ranking de sigmoid y no probabilidades calibradas.</p>'
            f'</article>'
        )

    cold_protocol = cold["protocol"]
    ncf_catalog = catalog["ContentNCF"]
    pop_catalog = catalog["Popularity"]
    cold_hit_pop = cold["Popularity"]["hit_rate_at_10"]
    cold_hit_profile = cold["ProfilePopularity"]["hit_rate_at_10"]

    html_text = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recomendación turística en India: evaluación técnica y resultados</title>
<style>
:root {{
  --ink:#17202a; --muted:#5d6875; --navy:#17324d; --blue:#1f78b4;
  --teal:#177e89; --gold:#b88a00; --paper:#f4f7f9; --line:#d7dde3;
}}
* {{ box-sizing:border-box; }}
@page {{ size:A4; margin:16mm 16mm 17mm 16mm;
  @top-left {{ content:"Módulo 3 · Sistema de recomendación"; font-size:8pt; color:#65727e; }}
  @bottom-right {{ content:"Página " counter(page) " de " counter(pages); font-size:8pt; color:#65727e; }}
}}
body {{ margin:0; color:var(--ink); font-family:"DejaVu Sans",Arial,sans-serif;
  font-size:9.7pt; line-height:1.48; background:#fff; }}
header.cover {{ min-height:250mm; background:linear-gradient(145deg,#17324d 0%,#285f83 72%,#177e89 100%);
  color:#fff; padding:28mm 18mm 20mm; display:flex; flex-direction:column; justify-content:center; }}
header.cover .eyebrow {{ text-transform:uppercase; letter-spacing:.12em; font-size:9pt; }}
header.cover h1 {{ color:#fff; font-size:31pt; line-height:1.12; margin:8mm 0 5mm; max-width:140mm; }}
header.cover .subtitle {{ font-size:14pt; max-width:145mm; line-height:1.35; }}
header.cover .meta {{ margin-top:12mm; border-top:1px solid rgba(255,255,255,.35); padding-top:5mm; }}
nav.toc {{ padding:7mm 0 4mm; }}
nav.toc h2 {{ border:none; }}
nav.toc ol {{ columns:2; column-gap:10mm; margin:0; padding-left:6mm; }}
nav.toc li {{ margin:.8mm 0; break-inside:avoid; }}
nav.toc a {{ color:var(--navy); text-decoration:none; }}
main {{ max-width:178mm; margin:auto; padding:0 0 12mm; }}
section {{ break-before:auto; margin:0 0 9mm; }}
h1,h2,h3,h4 {{ color:var(--navy); break-after:avoid; }}
h2 {{ font-size:19pt; border-bottom:1.2px solid var(--gold); padding-bottom:2mm; margin:9mm 0 4mm; }}
h3 {{ font-size:12.5pt; margin:6mm 0 2mm; }}
h4 {{ font-size:10.5pt; }}
p {{ margin:2mm 0 3mm; }}
.lead {{ font-size:11.3pt; color:#2b3c4b; border-left:3mm solid var(--teal); background:var(--paper);
  padding:4mm 5mm; margin:4mm 0 6mm; }}
.abstract {{ background:var(--paper); border:1px solid var(--line); border-radius:2mm; padding:5mm; }}
.keywords {{ color:var(--muted); font-size:8.8pt; }}
.grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:3mm; margin:4mm 0; }}
.card {{ border:1px solid var(--line); border-left:3mm solid var(--blue); padding:3mm; break-inside:avoid; }}
.card strong {{ display:block; color:var(--navy); font-size:13pt; }}
.case-card {{ border:1px solid var(--line); border-radius:2mm; padding:3mm 4mm; margin:3mm 0; break-inside:avoid; }}
.warning {{ border:1px solid #e3b85c; background:#fff8e9; padding:3mm 4mm; margin:4mm 0; break-inside:avoid; }}
table-container {{ display:block; break-inside:auto; margin:4mm 0 6mm; }}
.table-title {{ margin:0 0 1.5mm; }}
.data-table {{ border-collapse:collapse; width:100%; table-layout:fixed; margin:0; break-inside:auto; }}
.data-table th {{ background:var(--navy); color:#fff; font-size:8.2pt; padding:2mm 1.6mm; text-align:left; }}
.data-table td {{ border-bottom:.25mm solid var(--line); padding:1.8mm 1.6mm; vertical-align:top;
  font-size:8pt; overflow-wrap:anywhere; }}
.data-table tr {{ break-inside:avoid; }}
.data-table tr:nth-child(even) td {{ background:#f7f9fb; }}
.table-source {{ color:var(--muted); font-size:7.8pt; margin:1mm 0 0; }}
figure {{ margin:5mm 0 6mm; border:1px solid var(--line); padding:3mm; break-inside:avoid; background:#fff; }}
figure img {{ display:block; max-width:100%; max-height:105mm; width:auto; margin:auto; }}
figcaption {{ margin-top:2mm; text-align:left; color:#46545f; font-size:8pt; }}
.missing {{ color:#9c2f2f; }}
.formula {{ background:#f7f9fb; border-left:2mm solid var(--blue); padding:3mm 4mm;
  margin:3mm 0; font-family:"DejaVu Serif",serif; font-size:9.5pt; break-inside:avoid; }}
.result-highlight {{ background:#edf6fa; border:1px solid #bbd9e8; padding:4mm; margin:4mm 0; break-inside:avoid; }}
ol.references {{ padding-left:6mm; }} ol.references li {{ margin:2mm 0; break-inside:avoid; }}
code {{ font-size:8.5pt; background:#eef2f5; padding:.3mm .8mm; }}
.small {{ font-size:8.3pt; color:var(--muted); }}
footer {{ break-before:avoid; border-top:1px solid var(--line); padding-top:3mm; margin-top:8mm;
  color:var(--muted); font-size:8pt; }}
@media screen {{ body {{ background:#eef2f5; }} header.cover {{ min-height:260px; }} main,nav.toc {{ background:white; }} nav.toc {{ padding-left:20px; padding-right:20px; }} main {{ padding-left:20px; padding-right:20px; }} }}
</style>
</head>
<body>
<header class="cover">
  <div class="eyebrow">Redes Neuronales y Algoritmos Bioinspirados · Trabajo académico</div>
  <h1>Recomendación turística en India</h1>
  <p class="subtitle">Evaluación reproducible de Popularidad, Item-KNN, factorización SVD y Content-NCF</p>
  <div class="meta">
    <p><strong>Módulo 3</strong></p>
    <p>Informe técnico y análisis de resultados</p>
  </div>
</header>
<nav class="toc">
  <h2>Contenido</h2>
  <ol>
    <li><a href="#resumen">Resumen ejecutivo</a></li>
    <li><a href="#contexto">Contexto y objetivo</a></li>
    <li><a href="#datos">Dataset y caracterización</a></li>
    <li><a href="#preparacion">Preparación y partición</a></li>
    <li><a href="#protocolo">Protocolo experimental</a></li>
    <li><a href="#matematica">Fundamentación matemática</a></li>
    <li><a href="#modelos">Arquitectura y modelos</a></li>
    <li><a href="#resultados">Resultados y variabilidad</a></li>
    <li><a href="#usuarios">Cinco usuarios</a></li>
    <li><a href="#negocio">Análisis de negocio</a></li>
    <li><a href="#limitaciones">Limitaciones y ética</a></li>
    <li><a href="#conclusiones">Conclusiones</a></li>
  </ol>
</nav>
<main>
<section id="resumen">
  <h2>Resumen ejecutivo</h2>
  <div class="abstract">
    <p>Se evaluaron Popularidad, Item-KNN, factorización matricial por SVD truncada y una red neuronal con contenido (Content-NCF) sobre 1998 pares únicos usuario-destino. La matriz tiene densidad 0.002 y sparsity 0.998. Para una sola ejecución con semilla 42, la configuración final encontró cero positivos en K=5 y K=10 para Content-NCF; en K=20 obtuvo P=0.000652, R=0.013043 y NDCG=0.003401.</p>
    <p>En 30 semillas independientes, con el mismo protocolo y arquitectura seleccionada por validación, Content-NCF obtuvo en promedio P=0.001101, R=0.011014 y NDCG=0.005105 en K=10. La dispersión fue P@10 = 0.000612, R@10 = 0.006120 y NDCG@10 = 0.002972. No hubo fallos entre las 30 ejecuciones.</p>
  </div>
  <p class="keywords"><strong>Palabras clave:</strong> sistemas de recomendación, turismo, SVD, Content-NCF, Precision@K, Recall@K, NDCG@K, cold-start, reproducibilidad.</p>
  <div class="warning"><strong>Diferencia metodológica que explica las métricas distintas:</strong> la tabla de comparación corresponde a una ejecución base con semilla 42; la sección de variabilidad agrega 30 ejecuciones con semillas 1000–1029. Ambos conjuntos son compatibles: un promedio no tiene que coincidir con una ejecución individual y varias corridas pueden incluir métricas diferentes de cero.</div>
</section>

<section id="contexto">
  <h2>Contexto y objetivo</h2>
  <p>Una empresa de turismo podría utilizar las recomendaciones al iniciar una reserva o explorar destinos. El canal académico propuesto es una aplicación web o móvil; no existe una interfaz desplegada en el repositorio. El sistema debe mostrar como máximo 10 destinos y excluir opciones ya observadas en entrenamiento o validación.</p>
  <h3>Objetivo general</h3>
  <p>Determinar si Content-NCF, que combina interacciones con atributos de usuario y destino, aporta una mejora razonable frente a Popularidad, Item-KNN y SVD bajo el mismo protocolo.</p>
  <h3>Objetivos específicos</h3>
  <ul>
    <li>Caracterizar sparsity, ratings y distribución de interacciones.</li>
    <li>Construir una partición sin fuga entre train, validación y prueba.</li>
    <li>Implementar y comparar los cuatro modelos.</li>
    <li>Estimar variabilidad neuronal con semillas independientes.</li>
    <li>Analizar cold-start, concentración y recomendaciones individuales.</li>
  </ul>
</section>

<section id="datos">
  <h2>Caracterización del dataset</h2>
  <div class="grid">
    <div class="card"><strong>{diagnosis['users']}</strong>usuarios únicos</div>
    <div class="card"><strong>{diagnosis['destinations']}</strong>destinos únicos</div>
    <div class="card"><strong>{diagnosis['combined_pairs']}</strong>pares únicos usuario-destino</div>
    <div class="card"><strong>{diagnosis['matrix_density']:.3%}</strong>densidad; {diagnosis['matrix_sparsity']:.3%} sparsity</div>
  </div>
  <p>El conjunto contiene {diagnosis['reviews']} revisiones y {diagnosis['history']} registros de historial. Los ratings de ambas fuentes están en escala 1–5. No se detectaron valores faltantes ni filas completamente duplicadas en los cuatro archivos; no se encontraron referencias inválidas de usuario o destino.</p>
  <p>Las variables de usuario son ID, nombre, correo, preferencias, género, número de adultos y número de niños. Las variables de destino son ID, nombre, estado, tipo, popularidad y mejor época. Las interacciones incluyen IDs, rating, texto de review, fecha de visita e identificadores de registro.</p>
  <div class="warning"><strong>Procedencia.</strong> Los datos provienen del dataset <strong>Travel Recommendation Dataset</strong>, publicado por Aman Mehra en Kaggle: <a href="https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset">https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset</a>. La fuente y el nombre del autor se usan como procedencia de los archivos locales. Las características reales/sintéticas no deben inferirse únicamente de los patrones observados en los CSV.</div>
  {figure_html(figures_dir, "interaction_distributions", 1, "Distribución de interacciones por usuario y por destino", "Elaboración propia con combine_interactions y data_processing.py")}
</section>

<section id="preparacion">
  <h2>Preparación de datos y partición</h2>
  <p>Las tablas de reviews e historial se combinan mediante una unión de pares únicos usuario-destino. No existen parejas repetidas dentro del universo combinado. Se construyen índices internos para usuarios y destinos y una representación binaria de contenido.</p>
  <h3>Partición</h3>
  <p>Se utiliza una partición aleatoria por usuario: 1066 filas en train, 326 en validación y 606 en prueba. Las fechas presentes no forman una serie completa común a todos los usuarios, por lo que no se afirma una partición temporal. Los pares de train, validación y prueba tienen intersecciones iguales a cero.</p>
  <table class="small-table">
    <tr><th>Conjunto</th><th>Filas</th><th>Interacción con test</th></tr>
    <tr><td>Train</td><td>{partition['train_rows']}</td><td>{partition['train_test_pair_intersection']} pares compartidos</td></tr>
    <tr><td>Validation</td><td>{partition['val_rows']}</td><td>{partition['val_test_pair_intersection']} pares compartidos</td></tr>
    <tr><td>Test</td><td>{partition['test_rows']}</td><td>Conjunto reservado para evaluación</td></tr>
  </table>
  <p>Un usuario con una interacción queda en train. Para dos interacciones se reserva una para train y una para test. Para grupos con tres o más se reservan train, validación y test, manteniendo al menos una interacción de entrenamiento. No existen usuarios con train vacío.</p>
  <h3>Positivos y negativos</h3>
  <p>Un positivo es una interacción de train con rating mayor o igual a 4 para el entrenamiento neuronal, o una interacción de test con rating mayor o igual a 4 para evaluar ranking. Los negativos son destinos elegibles que no aparecen en ninguno de los pares observados por el usuario en train, validación o test. Con esta regla, los positivos de test no pueden etiquetarse como negativos.</p>
</section>

<section id="protocolo">
  <h2>Protocolo experimental</h2>
  <p>Todos los modelos usan los mismos índices, partición, universo de candidatos y valores K={5,10,20}. Los candidatos observados en train o validación se excluyen. Los modelos se evalúan únicamente sobre usuarios con positivos relevantes en test.</p>
  {table_numbered("table-hyper", 1, "Búsqueda de hiperparámetros de Content-NCF", hyper_table, "run_hyperparameter_search.py y hyperparameter_search.json")}
  <p>La búsqueda probó tres configuraciones con 30 épocas como máximo y seleccionó menor pérdida de validación. El test no participó en selección. La configuración ganadora fue embedding=8, hidden=16, LR=0.001, weight decay=1e-5 y batch=512. Su validation loss fue {hyper['selected']['validation_loss']:.6f}.</p>
</section>

<section id="matematica">
  <h2>Fundamentación matemática</h2>
  <h3>Matriz de interacciones</h3>
  <p>Sea U el conjunto de usuarios e I el conjunto de destinos. La matriz observada tiene |U|=999 filas y |I|=1000 columnas. Cada entrada indica una interacción o permanece no observada.</p>
  <div class="formula">R &isin; R<sup>|U|&times;|I|</sup>, &nbsp;&nbsp; density = |observados|/(|U||I|), &nbsp;&nbsp; sparsity = 1-density.</div>
  <p>Con 1998 pares únicos, density=1998/(999&times;1000)=0.002 y sparsity=0.998.</p>

  <h3>Popularidad ponderada</h3>
  <p>Para el destino i, C<sub>i</sub> es su número de interacciones y r̄<sub>i</sub> su rating medio de train.</p>
  <div class="formula">p<sub>i</sub> = 0.7 C<sub>i</sub> + 0.3 r̄<sub>i</sub>.</div>

  <h3>Item-KNN</h3>
  <p>El modelo representa cada destino mediante interacciones de usuarios. La similitud coseno es:</p>
  <div class="formula">cos(i,j) = (x<sub>i</sub><sup>T</sup>x<sub>j</sub>) / (||x<sub>i</sub>||||x<sub>j</sub>||).</div>
  <p>La puntuación combina los ratings observados por el usuario con pesos de similitud:</p>
  <div class="formula">r̂<sub>u,i</sub> = &Sigma;<sub>j&isin;N(u,i)</sub> |cos(i,j)|r<sub>u,j</sub> / &Sigma;<sub>j&isin;N(u,i)</sub>|cos(i,j)|.</div>
  <p>La implementación limita el vecindario a k=30 y excluye candidatos ya vistos.</p>

  <h3>Factorización SVD</h3>
  <p>Se crea una matriz centrada por usuario y se aproxima con SVD truncada de k=20 factores:</p>
  <div class="formula">M &asymp; U<sub>k</sub>&Sigma;<sub>k</sub>V<sub>k</sub><sup>T</sup>, &nbsp;&nbsp; r̂<sub>u,i</sub> = &mu;<sub>u</sub> + (U<sub>k</sub>&Sigma;<sub>k</sub>V<sub>k</sub><sup>T</sup>)<sub>u,i</sub>.</div>

  <h3>Content-NCF</h3>
  <p>Para el usuario u y destino i se obtiene un embedding de identificación y una representación de contenido. Las funciones implementadas son:</p>
  <div class="formula">e<sub>u</sub> = E<sub>u</sub>(u), &nbsp; e<sub>i</sub> = E<sub>i</sub>(i), &nbsp;
  c<sub>u</sub> = ReLU(W<sub>u</sub>f<sub>u</sub>+b<sub>u</sub>), &nbsp;
  c<sub>i</sub> = ReLU(W<sub>i</sub>f<sub>i</sub>+b<sub>i</sub>).</div>
  <div class="formula">z<sub>ui</sub> = [e<sub>u</sub>; c<sub>u</sub>; e<sub>i</sub>; c<sub>i</sub>], &nbsp;&nbsp;
  s<sub>ui</sub> = MLP(z<sub>ui</sub>).</div>
  <p>El MLP aplica Linear(4d,16), ReLU, Dropout(0.2), Linear(16,8), ReLU y Linear(8,1), para d=8 en la configuración final. El resultado s<sub>ui</sub> es un logit, no una probabilidad calibrada.</p>

  <h3>Pérdida y optimización</h3>
  <p>La probabilidad asociada al logit es &sigma;(s)=1/(1+e<sup>-s</sup>). Para y∈{0,1}:</p>
  <div class="formula">L<sub>BCE</sub> = -[y log(&sigma;(s))+(1-y)log(1-&sigma;(s))], &nbsp; y&isin;{0,1}.</div>
  <p><code>BCEWithLogitsLoss</code> aplica la forma numéricamente estable de esta expresión. Los positivos tienen rating >=4 en train; los negativos son destinos elegibles no observados por el usuario. Se usan cuatro negativos por usuario. Adam optimiza con LR=0.001 y weight decay=1e-5. Early stopping monitorea validation loss con paciencia 4.</p>

  <h3>Métricas de ranking</h3>
  <div class="formula">Precision@K = |R<sub>u</sub>&cap;&pi;<sub>u,K</sub>|/K.</div>
  <div class="formula">Recall@K = |R<sub>u</sub>&cap;&pi;<sub>u,K</sub>|/|R<sub>u</sub>|.</div>
  <p>Para relevancia binaria, NDCG usa:</p>
  <div class="formula">DCG@K=&Sigma;<sub>j=1</sub><sup>K</sup>1[&pi;<sub>u,j</sub>&isin;R<sub>u</sub>]/log<sub>2</sub>(j+1),
  &nbsp; NDCG@K=DCG@K/IDCG@K.</div>
  <p>La cobertura y la concentración son:</p>
  <div class="formula">Coverage@K=|&cup;<sub>u</sub>&pi;<sub>u,K</sub>|/|I|.</div>
  <p>El top-10 share mide la proporción de recomendaciones asignada a los destinos top-10 por frecuencia. Gini cuantifica desigualdad entre frecuencias de recomendaciones.</p>
</section>

<section id="modelos">
  <h2>Arquitectura y modelos</h2>
  {figure_html(figures_dir, "neural_architecture", 2, "Arquitectura real de Content-NCF", "Elaboración propia a partir de ContentNCF y neural_model_info.json")}
  <p>La arquitectura conserva 999 embeddings de usuario y 1000 embeddings de destino con dimensión 8. El código transforma las características binarias de usuario y destino a dimensión 8. Las cuatro representaciones se concatenan en dimensión 32, pasan por dos capas ocultas de 16 y 8 neuronas, con ReLU y dropout, y producen un único logit.</p>
  {figure_html(figures_dir, "neural_training", 3, "Curva de entrenamiento y validación de Content-NCF", "Elaboración propia con neural_training_history.csv")}
  <p>Para el checkpoint base seleccionado, el mejor estado corresponde a la época 6 y la ejecución registra parada en la época 10 con restauración del mejor estado. El checkpoint contiene 16985 parámetros entrenables y la carga produce scores equivalentes en la comprobación disponible.</p>
</section>

<section id="resultados">
  <h2>Resultados y variabilidad</h2>
  {table_numbered("table-comparison", 2, "Comparación de modelos en la ejecución base", model_table, "model_comparison.json y model_comparison.csv; ejecución base semilla 42")}
  {figure_html(figures_dir, "ranking_metrics", 4, "Precision, Recall y NDCG frente a K", "Elaboración propia con model_comparison.json")}
  <p>En la ejecución base, Content-NCF no recuperó positivos en K=5 ni K=10. En K=20 obtuvo Recall=0.013043 y NDCG=0.003401. No supera con evidencia consistente a todos los baselines en cada métrica: Item-KNN y SVD tienen métricas bajas pero no nulas en K=5 y K=10.</p>
  {table_numbered("table-catalog", 3, "Cobertura y concentración por modelo", catalog_table, "catalog_metrics.json")}
  {figure_html(figures_dir, "catalog_concentration", 5, "Cobertura y concentración de recomendaciones", "Elaboración propia con catalog_metrics.json")}
  <p>Popularidad concentra el 99.13% de las recomendaciones en los destinos más frecuentes del top-10 y solo cubre 1.1% del catálogo. Item-KNN y SVD presentan concentraciones superiores a 88%. Content-NCF mejora la cobertura a 11.0% y reduce el top-10 share a 52.22% en la ejecución base, pero su ganancia de ranking no puede extrapolarse sin variabilidad.</p>
  {table_numbered("table-seeds", 4, "Resumen de 30 semillas independientes de Content-NCF", seed_table, "neural_seed_experiment.csv y neural_seed_experiment.json")}
  {figure_html(figures_dir, "neural_seed_variability", 6, "Variabilidad de métricas entre semillas", "Elaboración propia con neural_seed_experiment.csv")}
  {figure_html(figures_dir, "neural_seed_boxplot", 7, "Distribución de Precision, Recall y NDCG por K", "Elaboración propia con neural_seed_experiment.csv")}
  <div class="result-highlight">
    <p><strong>Interpretación de variabilidad.</strong> Las 30 semillas producen 30 valores diferentes. En K=10, Recall medio=0.011014 con mínimo 0 y máximo 0.021739; NDCG medio=0.005105 con máximo 0.013576. Esto confirma que una ejecución con semilla 42 puede estar por debajo del promedio y explica por qué no debe presentarse como conflicto una tabla con ceros y otra con promedios positivos.</p>
  </div>
  {figure_html(figures_dir, "hyperparameter_search", 8, "Resultados de la búsqueda reducida", "Elaboración propia con hyperparameter_search.json")}
  {figure_html(figures_dir, "popularity_frequency", 9, "Popularidad histórica frente a frecuencia de recomendación", "Elaboración propia con datos de destinos y rankings")}
  {figure_html(figures_dir, "destination_tsne", 10, "Proyección t-SNE de representaciones de destino", "Elaboración propia con representación aprendida/combinada de Content-NCF")}
</section>

<section id="usuarios">
  <h2>Análisis de cinco usuarios</h2>
  {table_numbered("table-users", 5, "Perfil, historial y top-3 por modelo", five_users_table, "five_user_profiles.json")}
  {''.join(profile_sections)}
  <p>Las coincidencias observadas son descriptivas. Por ejemplo, un usuario con preferencias “Beaches, Historical” recibe destinos de costa o monumentos según modelos clásicos y NCF. Esto no demuestra preferencia futura ni una conversión. Los rankings de Item-KNN a menudo contienen scores cero para usuarios con poca señal y SVD puede recomendar los mismos cinco destinos con scores idénticos por filas poco informativas.</p>
</section>

<section id="negocio">
  <h2>Análisis de negocio</h2>
  <h3>Cold-start</h3>
  <p>La simulación elimina el historial disponible al momento de rankear y conserva perfil declarado, género, adultos y niños. Los candidatos siguen siendo los 1000 destinos. El positivo se define como un destino de test con rating >=4. Popularidad global alcanza hit-rate@10={cold_hit_pop:.6f}; Perfil-Popularidad alcanza {cold_hit_profile:.6f}. Ambos resultados son cercanos a cero y no demuestran diferencia robusta.</p>
  <p>Esta simulación no representa exactamente un nuevo cliente sin perfil: conserva atributos que no están disponibles en el caso extremo de “usuario completamente desconocido”. Por ello, el resultado solo es válido como experimento reproducible de historial oculto.</p>
  <h3>Concentración y capacidad</h3>
  <p>La concentración puede afectar saturación de rutas, inventario de reservas y diversidad comercial. Para una recomendación desplegada conviene monitorear cobertura, exposición por destino y fracciones de viajes menos populares.</p>
  <h3>Campaña de marketing</h3>
  <p>El destino con mayor popularidad observada es {html.escape(marketing['destination_name'])}, con popularidad {marketing['popularity_observed']:.6f}. El segmento contiene {marketing['segment_size']} usuarios cuya preferencia contiene “Beach”. No existen eventos de conversión reales.</p>
  <table-container id="table-marketing">
    <p class="table-title"><strong>Tabla 6. Escenarios hipotéticos de conversión.</strong></p>
    <table class="data-table">
      <tr><th>Tasa hipotética</th><th>Conversiones esperadas bajo la hipótesis</th><th>Interpretación</th></tr>
      <tr><td>1%</td><td>3</td><td>Hipótesis, no observación</td></tr>
      <tr><td>2%</td><td>7</td><td>Hipótesis, no observación</td></tr>
      <tr><td>5%</td><td>17</td><td>Hipótesis, no observación</td></tr>
    </table>
    <p class="table-source">Fuente: marketing_scenario.json y tamaño objetivo real del segmento.</p>
  </table-container>
  <p>Una estimación real requeriría una campaña piloto o prueba A/B con reservas/clics verificables y una tasa calibrada por destino.</p>
</section>

<section id="limitaciones">
  <h2>Limitaciones y consideraciones éticas</h2>
  <ul>
    <li>La procedencia está documentada desde Kaggle; el carácter real/sintético requiere una declaración explícita de la fuente original.</li>
    <li>Solo existen 1998 pares únicos sobre 999000 combinaciones posibles.</li>
    <li>Ratings no equivalen a satisfacción futura, clic ni reserva.</li>
    <li>Los resultados top-K son especialmente sensibles a pocos positivos por usuario.</li>
    <li>La partición es aleatoria por usuario y no temporal.</li>
    <li>Los IDs y atributos personales deben mantenerse anonimizados.</li>
    <li>La concentración puede sesgar exposición hacia destinos populares.</li>
    <li>Los scores neuronales no están calibrados como probabilidad de compra.</li>
  </ul>
</section>

<section id="conclusiones">
  <h2>Conclusiones</h2>
  <p><strong>¿Se cumplió el objetivo académico?</strong> Sí, se construyó una comparación reproducible de tres baselines y una red con contenido. La evidencia permite evaluar el aporte sin asumir superioridad.</p>
  <p><strong>¿Qué modelo obtuvo mejores resultados?</strong> En el agregado de 30 semillas, Content-NCF tuvo NDCG@10 medio=0.005105 frente a 0.002743 de Item-KNN y SVD en una ejecución distinta de agregación; comparar promedios de semillas solo con modelos deterministas requiere mantener esta diferencia entre protocolos. En el pipeline base, Content-NCF no supera claramente a los baselines en todos los K. Por tanto, no se recomienda declararlo ganador absoluto.</p>
  <p><strong>¿Qué tan útiles son los resultados?</strong> Son útiles para demostrar la metodología y límites del dataset, pero insuficientes para producción. Las métricas absolutas son bajas y la sparsity es extrema.</p>
  <p><strong>¿Qué se necesitaría para producción?</strong> Más interacciones reales, datos temporales, registro de clics/reservas, calibración probabilística, validación fuera de muestra y monitorización de diversidad, sesgo y popularidad.</p>
  <p><strong>Trabajo futuro razonable:</strong> probar tiempos por usuario, añadir datos de contexto y reserva, comparar con una muestra temporal real, calibrar scores y realizar un experimento A/B con métricas de negocio.</p>
</section>

<section>
  <h2>Bibliografía</h2>
  <ol class="references">
    <li>He, X., Liao, L., Zhang, H., Nie, L., Hu, X., &amp; Chua, T.-S. (2017). Neural collaborative filtering. <i>Proceedings of the 26th International Conference on World Wide Web</i>, 173–182. https://doi.org/10.1145/3038912.3052569</li>
    <li>Koren, Y., Bell, R., &amp; Volinsky, C. (2009). Matrix factorization techniques for recommender systems. <i>IEEE Computer</i>, <i>42</i>(8), 30–37. https://doi.org/10.1109/MC.2009.263</li>
    <li>Mehra, A. <i>Travel Recommendation Dataset</i>. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset</li>
    <li>Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. <i>Advances in Neural Information Processing Systems, 32</i>. https://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library</li>
    <li>Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research, 12</i>, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html</li>
  </ol>
</section>
<footer>
  Documento generado automáticamente desde los resultados almacenados del proyecto. Los datos proceden del dataset de Aman Mehra publicado en Kaggle. No contiene conversiones observadas ni presenta una clasificación real/sintética no respaldada por la fuente.
</footer>
</main>
</body>
</html>
"""

    html_path = reports_dir / "final_report.html"
    html_path.write_text(html_text, encoding="utf-8")
    pdf_path = reports_dir / "final_report.pdf"
    HTML(filename=str(html_path), base_url=str(project_dir)).write_pdf(str(pdf_path))
    print(f"Generated {html_path}")
    print(f"Generated {pdf_path}")


if __name__ == "__main__":
    main()
