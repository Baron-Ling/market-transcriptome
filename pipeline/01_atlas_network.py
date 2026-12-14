"""Expression atlas, co-expression modules, sector enrichment and rolling co-expression networks (FTSE 100).

Biology -> market mapping
  gene                      -> stock
  expression level          -> realised volatility (log2 fold change vs own median), or drawdown below the 52-week high (log2)
  library-size normalisation-> removing the market mode (first common factor) before clustering
  WGCNA co-expression module-> cluster of stocks on residual correlation distance
  GO / pathway enrichment   -> hypergeometric test of sector over-representation in each module
"""
import json
import numpy as np
import pandas as pd
import networkx as nx
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from scipy.stats import hypergeom
from sklearn.metrics import silhouette_score
from scipy.linalg import orthogonal_procrustes
from common import load_ftse, log_returns, FTSE_META, OUT, bh_fdr

px = load_ftse()
r = log_returns(px)
tick = list(r.columns)
N = len(tick)

# ---------------------------------------------------------------- normalisation: remove market mode
def remove_market_mode(ret):
    X = (ret - ret.mean()) / ret.std()
    m = X.mean(axis=1).values
    beta = (X.values * m[:, None]).sum(0) / (m ** 2).sum()
    return X.values - np.outer(m, beta)

def corr_dist(C):
    D = np.sqrt(np.clip(0.5 * (1 - C), 0, None))
    np.fill_diagonal(D, 0)
    return D

C_raw = r.corr().values
res = remove_market_mode(r)
C_res = np.corrcoef(res.T)
D_res = corr_dist(C_res)
Z = linkage(squareform(D_res, checks=False), "average", optimal_ordering=True)

# choose number of modules: best silhouette with every module >= 3 stocks
best = None
for k in range(5, 13):
    lab = fcluster(Z, k, "maxclust")
    if np.bincount(lab)[1:].min() < 3:
        continue
    s = silhouette_score(D_res, lab, metric="precomputed")
    if best is None or s > best[0]:
        best = (s, k, lab)
sil, K, labels = best
print(f"modules: k={K}, silhouette={sil:.3f}, sizes={np.bincount(labels)[1:]}")

dn = dendrogram(Z, no_plot=True)
order = [int(i) for i in dn["leaves"]]
# relabel modules in leaf order so colours run along the dendrogram
remap, nxt = {}, 0
for i in order:
    if labels[i] not in remap:
        remap[labels[i]] = nxt
        nxt += 1
module = np.array([remap[l] for l in labels])

# ---------------------------------------------------------------- sector enrichment (hypergeometric)
sectors = [FTSE_META[t][1] for t in tick]
sector_names = sorted(set(sectors))
enrich = []
for m in range(K):
    members = module == m
    for s in sector_names:
        in_s = np.array([x == s for x in sectors])
        k_obs = int((members & in_s).sum())
        p = hypergeom.sf(k_obs - 1, N, in_s.sum(), members.sum()) if k_obs > 0 else 1.0
        enrich.append(dict(module=m, sector=s, k=k_obs, K=int(in_s.sum()), n=int(members.sum()), p=float(p)))
q = bh_fdr([e["p"] for e in enrich])
for e, qq in zip(enrich, q):
    e["q"] = float(qq)
    e["fold"] = (e["k"] / e["n"]) / (e["K"] / N)

module_info = []
for m in range(K):
    rows = sorted([e for e in enrich if e["module"] == m and e["k"] > 0], key=lambda e: e["p"])
    top = rows[0]
    sig = [e for e in rows if e["q"] < 0.1]
    name = " + ".join(e["sector"] for e in (sig[:2] if sig else rows[:1]))
    module_info.append(dict(id=m, size=int((module == m).sum()), label=name,
                            top_sector=top["sector"], top_p=top["p"], top_q=top["q"], top_fold=top["fold"],
                            members=[tick[i] for i in range(N) if module[i] == m]))
    print(f"M{m+1} ({module_info[-1]['size']}): {name}  p={top['p']:.2g} q={top['q']:.2g}  ",
          ", ".join(FTSE_META[t][0] for t in module_info[-1]["members"]))

# ---------------------------------------------------------------- weekly expression matrices
wk_ret = r.resample("W-FRI").sum()
wk_ret = wk_ret[wk_ret.index <= r.index[-1] + pd.Timedelta(days=6)]
ret_z = (wk_ret - wk_ret.mean()) / wk_ret.std()
vol = r.rolling(21).std() * np.sqrt(252)
wk_vol = vol.resample("W-FRI").last().reindex(wk_ret.index).bfill()
vol_lfc = np.log2(wk_vol / vol.median())
wk_px = px.resample("W-FRI").last().reindex(wk_ret.index).ffill()
drawdown = np.log2(wk_px / wk_px.rolling(52, min_periods=1).max())   # repression: log2 distance below the 52-week high

# ---------------------------------------------------------------- rolling co-expression networks
WIN, STEP = 126, 21
ends = list(range(WIN, len(r) + 1, STEP))
prev = None
frames = []
idx_mod = [np.where(module == m)[0] for m in range(K)]
for e in ends:
    w = r.iloc[e - WIN:e]
    C = np.corrcoef(w.values.T)
    D = corr_dist(C)
    # classical MDS to 3D
    J = np.eye(N) - 1 / N
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    top3 = np.argsort(vals)[::-1][:3]
    X = vecs[:, top3] * np.sqrt(np.clip(vals[top3], 0, None))
    if prev is not None:  # rotation-only Procrustes to keep orientation stable between frames
        R, _ = orthogonal_procrustes(X, prev)
        X = X @ R
    prev = X
    off = C[np.triu_indices(N, 1)]
    lam = np.linalg.eigvalsh(C)
    # modularity of the fixed module partition on the positive-weight graph ("module integrity")
    Wt = np.clip(C, 0, None); np.fill_diagonal(Wt, 0)
    G = nx.from_numpy_array(Wt)
    Q = nx.community.modularity(G, [set(ix) for ix in idx_mod], weight="weight")
    # edges: maximum spanning tree backbone + strong links
    T = nx.maximum_spanning_tree(G)
    ed = {(min(a, b), max(a, b)) for a, b in T.edges()}
    iu = np.argwhere(np.triu(C, 1) > 0.6)
    strong = sorted(((C[a, b], a, b) for a, b in iu), reverse=True)[:400]
    ed |= {(a, b) for _, a, b in strong}
    frames.append(dict(
        date=str(r.index[e - 1].date()),
        pos=np.round(X, 3).tolist(),
        edges=[[int(a), int(b), int(round(C[a, b] * 100))] for a, b in sorted(ed)],
        mean_corr=float(off.mean()),
        absorption=float(lam[-1] / N),
        modularity=float(Q),
    ))
print(f"network frames: {len(frames)}; max edges {max(len(f['edges']) for f in frames)}")

# ---------------------------------------------------------------- export
q8 = lambda df, s: np.clip(np.round(df.values.T * s), -127, 127).astype(int).tolist()
out = dict(
    tickers=tick,
    names=[FTSE_META[t][0] for t in tick],
    sectors=sectors,
    module=module.tolist(),
    modules=module_info,
    enrichment=enrich,
    silhouette=sil,
    order=order,
    dendro=dict(icoord=dn["icoord"], dcoord=dn["dcoord"]),
    weeks=[str(d.date()) for d in wk_ret.index],
    drawdown=q8(drawdown.clip(-6, 0), 20),  # /20 -> log2(price / 52-week high)
    vol_lfc=q8(vol_lfc.clip(-6, 6), 20),    # /20 -> log2 fold change
    net=dict(window=WIN, step=STEP, frames=frames),
    corr_full_mean=float(C_raw[np.triu_indices(N, 1)].mean()),
)
(OUT / "atlas_network.json").write_text(json.dumps(out, separators=(",", ":")))
mc = pd.Series([f["mean_corr"] for f in frames], index=pd.to_datetime([f["date"] for f in frames]))
print("mean corr: min %.2f (%s) max %.2f (%s)" % (mc.min(), mc.idxmin().date(), mc.max(), mc.idxmax().date()))
print("size MB", (OUT / "atlas_network.json").stat().st_size / 1e6)
