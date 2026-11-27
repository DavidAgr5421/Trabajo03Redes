"""Variables de calendario conocidas con antelación (contrato 3).

Festivos: paquete `holidays` (Colombia; Ley 51 de 1983 / Ley Emiliani, incluye traslados a lunes).
Vacaciones escolares: APROXIMACIÓN del calendario A colombiano (no es un dato oficial por año):
15-jun a 15-jul, 1-dic a 20-ene y Semana Santa. Semana Santa = domingo de ramos a domingo de pascua.
"""
import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

COLUMNAS = ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "festivo", "puente", "semana_santa",
            "dias_a_festivo", "vacaciones_escolares"]
MAX_DIAS_A_FESTIVO = 30  # se trunca para acotar la variable


def _festivos(anios):
    return pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in holidays.Colombia(years=list(anios)).keys()))


def calendario(fechas) -> pd.DataFrame:
    """DataFrame indexado por fecha con columnas numéricas float32 (ver COLUMNAS)."""
    fechas = pd.DatetimeIndex(pd.to_datetime(fechas)).normalize()
    anios = range(fechas.year.min() - 1, fechas.year.max() + 2)
    fest = _festivos(anios)
    es_fest = fechas.isin(fest)
    dow = fechas.day_of_week.values
    doy = fechas.day_of_year.values

    # puente: festivo en lunes -> viernes/sábado/domingo previos; también el propio lunes festivo
    lunes_fest = fest[fest.day_of_week == 0]
    puente = np.zeros(len(fechas), dtype=bool)
    for lf in lunes_fest:
        puente |= fechas.isin([lf - pd.Timedelta(days=k) for k in (1, 2, 3)])
    # festivo en viernes también genera fin de semana largo (sábado y domingo siguientes)
    for vf in fest[fest.day_of_week == 4]:
        puente |= fechas.isin([vf + pd.Timedelta(days=k) for k in (1, 2)])

    ss = np.zeros(len(fechas), dtype=bool)
    vac = np.zeros(len(fechas), dtype=bool)
    for a in anios:
        pascua = pd.Timestamp(easter(a))
        ss |= (fechas >= pascua - pd.Timedelta(days=7)) & (fechas <= pascua)
        vac |= (fechas >= pd.Timestamp(a, 6, 15)) & (fechas <= pd.Timestamp(a, 7, 15))
        vac |= (fechas >= pd.Timestamp(a, 12, 1)) & (fechas <= pd.Timestamp(a + 1, 1, 20))
    vac |= ss

    # días hasta el próximo festivo (0 si hoy es festivo), truncado
    pos = fest.searchsorted(fechas)
    prox = fest[np.minimum(pos, len(fest) - 1)]
    dias = np.minimum((prox - fechas).days.values, MAX_DIAS_A_FESTIVO)

    out = pd.DataFrame({
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "festivo": es_fest, "puente": puente, "semana_santa": ss,
        "dias_a_festivo": dias, "vacaciones_escolares": vac,
    }, index=fechas)
    out.index.name = "fecha"
    return out[COLUMNAS].astype("float32")


if __name__ == "__main__":
    c = calendario(pd.date_range("2026-03-18", "2026-04-08"))
    print(c.to_string())
