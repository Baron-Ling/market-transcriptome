"""Shared data loading for the Market Transcriptome pipeline.

Data sources (daily adjusted close prices, via the skfolio-datasets repository on GitHub):
  * FTSE 100: 64 constituents, 2000-01-04 to 2023-05-31  -> the "time-course experiment"
  * NASDAQ: 1,455 stocks, 2018-01-02 to 2023-05-31       -> the "high-throughput screen"
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
OUT = ROOT / "data_out"
OUT.mkdir(exist_ok=True)

# Hand-curated sector (GICS-style) and company names for the 64 FTSE stocks.
FTSE_META = {
    "AAL.L": ("Anglo American", "Materials"), "ABF.L": ("Associated British Foods", "Consumer Staples"),
    "AHT.L": ("Ashtead", "Industrials"), "ANTO.L": ("Antofagasta", "Materials"),
    "AV.L": ("Aviva", "Financials"), "AZN.L": ("AstraZeneca", "Health Care"),
    "BA.L": ("BAE Systems", "Industrials"), "BARC.L": ("Barclays", "Financials"),
    "BATS.L": ("British American Tobacco", "Consumer Staples"), "BDEV.L": ("Barratt Developments", "Consumer Discretionary"),
    "BKG.L": ("Berkeley Group", "Consumer Discretionary"), "BLND.L": ("British Land", "Real Estate"),
    "BNZL.L": ("Bunzl", "Industrials"), "BP.L": ("BP", "Energy"),
    "BT-A.L": ("BT Group", "Communication"), "CNA.L": ("Centrica", "Utilities"),
    "CRDA.L": ("Croda", "Materials"), "DGE.L": ("Diageo", "Consumer Staples"),
    "FCIT.L": ("F&C Investment Trust", "Financials"), "GSK.L": ("GSK", "Health Care"),
    "HLMA.L": ("Halma", "Industrials"), "HSBA.L": ("HSBC", "Financials"),
    "HSX.L": ("Hiscox", "Financials"), "III.L": ("3i Group", "Financials"),
    "IMB.L": ("Imperial Brands", "Consumer Staples"), "INF.L": ("Informa", "Communication"),
    "JD.L": ("JD Sports", "Consumer Discretionary"), "JMAT.L": ("Johnson Matthey", "Materials"),
    "KGF.L": ("Kingfisher", "Consumer Discretionary"), "LAND.L": ("Land Securities", "Real Estate"),
    "LGEN.L": ("Legal & General", "Financials"), "LLOY.L": ("Lloyds Banking Group", "Financials"),
    "NG.L": ("National Grid", "Utilities"), "NWG.L": ("NatWest Group", "Financials"),
    "NXT.L": ("Next", "Consumer Discretionary"), "PRU.L": ("Prudential", "Financials"),
    "PSN.L": ("Persimmon", "Consumer Discretionary"), "PSON.L": ("Pearson", "Communication"),
    "REL.L": ("RELX", "Industrials"), "RIO.L": ("Rio Tinto", "Materials"),
    "RKT.L": ("Reckitt", "Consumer Staples"), "RR.L": ("Rolls-Royce", "Industrials"),
    "RTO.L": ("Rentokil Initial", "Industrials"), "SBRY.L": ("Sainsbury's", "Consumer Staples"),
    "SDR.L": ("Schroders", "Financials"), "SGE.L": ("Sage Group", "Technology"),
    "SGRO.L": ("Segro", "Real Estate"), "SMDS.L": ("DS Smith", "Materials"),
    "SMIN.L": ("Smiths Group", "Industrials"), "SMT.L": ("Scottish Mortgage", "Financials"),
    "SN.L": ("Smith & Nephew", "Health Care"), "SPX.L": ("Spirax-Sarco", "Industrials"),
    "SSE.L": ("SSE", "Utilities"), "STAN.L": ("Standard Chartered", "Financials"),
    "STJ.L": ("St James's Place", "Financials"), "SVT.L": ("Severn Trent", "Utilities"),
    "TSCO.L": ("Tesco", "Consumer Staples"), "TW.L": ("Taylor Wimpey", "Consumer Discretionary"),
    "ULVR.L": ("Unilever", "Consumer Staples"), "UU.L": ("United Utilities", "Utilities"),
    "VOD.L": ("Vodafone", "Communication"), "WEIR.L": ("Weir Group", "Industrials"),
    "WPP.L": ("WPP", "Communication"), "WTB.L": ("Whitbread", "Consumer Discretionary"),
}

# Market events used throughout (date = day the transition is dated to).
EVENTS = [
    ("gfc", "Lehman collapse", "2008-09-15", "endogenous"),
    ("euro", "Euro debt crisis sell-off", "2011-08-01", "endogenous"),
    ("brexit", "Brexit referendum", "2016-06-24", "exogenous"),
    ("covid", "COVID-19 crash", "2020-02-20", "exogenous"),
    ("gilt", "Gilt / LDI crisis", "2022-09-23", "endogenous"),
]


def load_ftse():
    px = pd.read_csv(RAW / "ftse100.csv.gz", index_col=0, parse_dates=True).sort_index()
    px = px.ffill().dropna()
    assert set(px.columns) == set(FTSE_META), "sector map out of sync"
    return px


def load_nasdaq():
    px = pd.read_csv(RAW / "nasdaq.csv.gz", index_col=0, parse_dates=True).sort_index()
    return px.ffill().dropna(axis=1)


def log_returns(px):
    return np.log(px).diff().iloc[1:]


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out
