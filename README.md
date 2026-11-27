# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

Sistema integrado para una empresa de transporte intermunicipal: pronóstico de demanda y planeación de
la operación (Módulo 1), clasificación de conducción distractiva (Módulo 2) y recomendación de destinos
(Módulo 3). Curso Redes neuronales y algoritmos bioinspirados, Universidad Nacional de Colombia, 2026-02.

## Instalación

```bash
python -m venv .venv            # Python 3.12
.venv\Scripts\activate           # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # o la rueda CPU
pip install -r requirements.txt
```

## Módulo 1 — Pronóstico de demanda (`modulo1_demanda/`)

Datos crudos (no versionados por tamaño, 768 MB): *Operación de pasajeros y despacho de vehículos en la
modalidad de transporte de pasajeros por carretera* (Superintendencia de Transporte, datos.gov.co) y
DIVIPOLA (DANE), ubicados en la carpeta padre del repositorio. Las series procesadas que usan los modelos
sí están versionadas en `modulo1_demanda/data/processed/`, así que los experimentos no requieren los crudos.

| Comando | Qué hace | Tiempo (RTX 3060) |
|---|---|---|
| `python modulo1_demanda/ejecutar_parteB.py --demo` | 3 semillas de la red final + Pregunta 3 + figuras | ~1 min |
| `python modulo1_demanda/ejecutar_parteB.py --demo --familia rnn --set lr=0.003` | modificación en vivo de un hiperparámetro | ~1 min |
| `python modulo1_demanda/ejecutar_parteB.py --completo` | referencias, búsqueda (40 trials × 2), 30 semillas × 2, Q3, figuras | ~35 min |
| `python modulo1_demanda/src/preparar_series.py` | regenera las series desde el CSV crudo | ~10 s |
| `python modulo1_demanda/src/valor_pronostico.py --ocupacion 0.9 --cuantil-col q90` | Pregunta 3 con otros parámetros | segundos |

Configuración (sin editar código): `modulo1_demanda/config/*.yaml` (`datos`, `evaluacion`, `redes`,
`mejor_mlp`, `mejor_rnn`, `operacion`). Semillas: búsqueda con sampler de semilla 0; redes finales con
semillas 0–29. Documentación: `modulo1_demanda/docs/` (fundamentación matemática y resultados de la Parte B)
y `modulo1_demanda/DISENO_PARTE_B.md` (contratos entre scripts).

## Módulos 2 y 3

Pendientes de integración por los demás integrantes.
