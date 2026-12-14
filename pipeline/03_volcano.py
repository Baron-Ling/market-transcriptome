"""Differential expression screen on 1,455 NASDAQ stocks (an event study written as a DE analysis).

  RNA-seq concept            -> market version
  baseline condition         -> trailing calm year before each event
  treatment                  -> the event window (e.g. COVID crash)
  library-size normalisation -> remove each stock's market exposure (beta to the equal-weighted NASDAQ index)
  log2 fold change           -> log2 of the market-adjusted price ratio over the event window
  per-gene dispersion        -> each stock's residual daily volatility in the baseline year
  test statistic             -> z = CAR / (sigma_resid * sqrt(n_days))  (cumulative abnormal return)
  multiple testing           -> Benjamini-Hochberg FDR across all 1,455 stocks
  co-expression modules      -> clusters of stocks on baseline residual correlation; enrichment of
                                up/down hits in each module by hypergeometric test
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm, hypergeom
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from common import load_nasdaq, log_returns, OUT, RAW, bh_fdr

px = load_nasdaq()
r = log_returns(px)
mkt = r.mean(axis=1)
tick = list(r.columns)
sp = pd.read_csv(RAW / "constituents.csv").set_index("Symbol")

CONTRASTS = [
    ("crash", "COVID crash", "2020-02-19", "2020-03-23", "2019-01-01", "2020-01-31"),
    ("recovery", "COVID recovery", "2020-03-23", "2020-08-31", "2019-01-01", "2020-01-31"),
    ("rates", "2022 rate shock", "2021-12-31", "2022-12-30", "2021-01-01", "2021-11-30"),
]

# modules from the 2019 baseline (residual correlation, average linkage)
base = r.loc["2019-01-01":"2020-01-31"]
b_beta = (base.values * (mkt.loc[base.index].values - mkt.loc[base.index].mean())[:, None]).sum(0) / ((mkt.loc[base.index] - mkt.loc[base.index].mean()) ** 2).sum()
res_b = base.values - np.outer(mkt.loc[base.index].values, b_beta)
C = np.corrcoef(res_b.T)
D = np.sqrt(np.clip(0.5 * (1 - C), 0, None)); np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), "average")
NMOD = 10
lab = fcluster(Z, NMOD, "maxclust")
# fold tiny clusters into an "unassigned" group (grey module, like WGCNA's)
counts = np.bincount(lab)
big = [c for c in np.argsort(counts)[::-1] if counts[c] >= 15][:9]
module = np.array([big.index(l) if l in big else -1 for l in lab])
mod_info = []
for m in range(len(big)):
    mem = [tick[i] for i in np.where(module == m)[0]]
    known = sp.reindex(mem)["GICS Sector"].dropna()
    vc = known.value_counts()
    mod_info.append(dict(id=m, size=len(mem), known=int(len(known)),
                         top_sector=(vc.index[0] if len(vc) else None),
                         top_share=(float(vc.iloc[0] / len(known)) if len(vc) else None),
                         examples=[t for t in mem if t in sp.index][:6] or mem[:6]))
    print(f"N-M{m+1}: {len(mem)} stocks; known sector {mod_info[-1]['top_sector']} {vc.iloc[0] if len(vc) else 0}/{len(known)}; e.g. {mod_info[-1]['examples']}")
print("unassigned:", int((module == -1).sum()))

out = dict(tickers=tick, module=module.tolist(), modules=mod_info,
           sector=[sp["GICS Sector"].get(t) if t in sp.index else None for t in tick],
           name=[sp["Security"].get(t) if t in sp.index else None for t in tick], contrasts=[])

for key, name, a, b, b0, b1 in CONTRASTS:
    bl = r.loc[b0:b1]
    m_bl = mkt.loc[bl.index]
    beta = ((bl.values - bl.values.mean(0)) * (m_bl.values - m_bl.mean())[:, None]).sum(0) / ((m_bl - m_bl.mean()) ** 2).sum()
    resid = bl.values - np.outer(m_bl.values, beta)
    sig = resid.std(0, ddof=1)
    ev = r.loc[a:b].iloc[1:]   # returns after the start date up to and including the end date
    n = len(ev)
    raw_lr = ev.values.sum(0)
    car = raw_lr - beta * mkt.loc[ev.index].sum()
    z = car / (sig * np.sqrt(n))
    p = 2 * norm.sf(np.abs(z))
    q = bh_fdr(p)
    lfc = car / np.log(2)
    raw_lfc = raw_lr / np.log(2)
    up = (q < 0.05) & (lfc > 0); dn = (q < 0.05) & (lfc < 0)
    enr = []
    for m in range(len(big)):
        mm = module == m
        for direction, hit in (("up", up), ("down", dn)):
            k = int((mm & hit).sum())
            pe = float(hypergeom.sf(k - 1, len(tick), hit.sum(), mm.sum())) if k else 1.0
            enr.append(dict(module=m, dir=direction, k=k, n=int(mm.sum()), hits=int(hit.sum()), p=pe))
    qe = bh_fdr([e["p"] for e in enr])
    for e, qq in zip(enr, qe): e["q"] = float(qq)
    order = np.argsort(q)
    print(f"{name}: n={n} days, market log2FC={mkt.loc[ev.index].sum()/np.log(2):+.2f}; up={up.sum()} down={dn.sum()}; "
          f"top: {[tick[i] for i in order[:8]]}")
    for e in sorted(enr, key=lambda e: e['p'])[:4]:
        print("   enrichment", e)
    out["contrasts"].append(dict(key=key, name=name, start=a, end=b, baseline=[b0, b1], n_days=n,
                                 market_lfc=float(mkt.loc[ev.index].sum() / np.log(2)),
                                 lfc=np.round(lfc, 3).tolist(), raw_lfc=np.round(raw_lfc, 3).tolist(),
                                 beta=np.round(beta, 3).tolist(),
                                 nlp=np.round(-np.log10(np.maximum(p, 1e-300)), 3).tolist(),
                                 q=[float(f"{v:.3g}") for v in q], n_up=int(up.sum()), n_down=int(dn.sum()),
                                 enrichment=enr))

(OUT / "volcano.json").write_text(json.dumps(out, separators=(",", ":")).replace("NaN", "null"))
print("size MB", (OUT / "volcano.json").stat().st_size / 1e6)
