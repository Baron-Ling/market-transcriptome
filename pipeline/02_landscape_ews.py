"""Waddington landscapes and early warning signals.

Part A: theory. A distressed-fund feedback loop written as an autoactivating gene:
    dx/dt = f(x; s) = s + x^n / (K^n + x^n) - delta * x
  x     = fraction of leveraged capital in distress ("expression" of the stress gene)
  s     = external stress (bifurcation parameter)
  Hill  = forced selling that pushes prices down and creates more distress (positive feedback)
  delta = recovery / deleveraging rate
  Potential V(x; s) = -integral f dx gives the Waddington landscape.
  Near the saddle-node the dominant eigenvalue f'(x*) -> 0, so lag-1 autocorrelation
  exp(f' dt) -> 1 and variance sigma^2 / (2|f'|) blows up: critical slowing down.

Part B: data (FTSE 100, equal-weighted index).
  1. Empirical landscape (potential analysis, Livina et al. 2010): U(x, t) = -ln p_t(x) where x is
     log realised volatility and p_t is a KDE over a trailing 2-year window.
  2. Early warning signals before five events: rolling AR(1) and SD of the detrended log index,
     and rolling mean pairwise correlation. Trend measured by Kendall's tau over 500 trading days
     before each event; significance from 200 multivariate phase-randomised surrogates
     (Prichard & Theiler 1994), which keep every stock's spectrum and cross-correlation but
     destroy any slow build-up.
"""
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, gaussian_kde
from scipy.signal import find_peaks
from common import load_ftse, log_returns, EVENTS, OUT

rng = np.random.default_rng(7)

# ============================================================ Part A: model
K, n, delta, sigma = 1.0, 4, 0.6, 0.06
f = lambda x, s: s + x ** n / (K ** n + x ** n) - delta * x
fp = lambda x, s: n * K ** n * x ** (n - 1) / (K ** n + x ** n) ** 2 - delta

xg = np.linspace(0, 2.2, 140)
sg = np.linspace(0, 0.32, 90)
hill_int = np.concatenate([[0], np.cumsum(0.5 * (xg[1:] ** n / (1 + xg[1:] ** n) + xg[:-1] ** n / (1 + xg[:-1] ** n)) * np.diff(xg))])
V = np.array([-(s * xg + hill_int - delta * xg ** 2 / 2) for s in sg])  # [s][x]

# bifurcation diagram: all roots of f for each s
xf = np.linspace(0, 2.6, 26001)
branches = []
for s in sg:
    y = f(xf, s)
    idx = np.where(np.sign(y[1:]) != np.sign(y[:-1]))[0]
    roots = [float(xf[i] - y[i] * (xf[i + 1] - xf[i]) / (y[i + 1] - y[i])) for i in idx]
    branches.append([[round(x0, 4), bool(fp(x0, s) < 0)] for x0 in roots])
bist = [float(s) for s, b in zip(sg, branches) if len(b) == 3]
s_lo, s_hi = min(bist), max(bist)
# refine tipping points
def n_roots(s):
    y = f(xf, s); return int((np.sign(y[1:]) != np.sign(y[:-1])).sum())
def refine(a, b, want3_at_a):
    for _ in range(40):
        m = 0.5 * (a + b)
        if (n_roots(m) == 3) == want3_at_a: a = m
        else: b = m
    return 0.5 * (a + b)
s_hi = refine(s_hi, s_hi + 0.01, True)
s_lo = refine(s_lo, s_lo - 0.01, True)
print(f"bistable for s in [{s_lo:.4f}, {s_hi:.4f}]")

# theoretical EWS along the lower (calm) branch
dt = 1.0
theory = []
for s in np.linspace(0, s_hi * 0.999, 60):
    y = f(xf, s); i = np.where(np.sign(y[1:]) != np.sign(y[:-1]))[0][0]
    x0 = xf[i]; lam = fp(x0, s)
    theory.append(dict(s=float(s), x=float(x0), lam=float(lam), ac1=float(np.exp(lam * dt)),
                       sd=float(np.sqrt(sigma ** 2 / (2 * abs(lam))))))

# stochastic simulation: slow ramp of stress up past the tipping point, then back down (hysteresis)
T, h = 3000, 0.05
steps = int(T / h)
tt = np.arange(steps) * h
s_path = np.interp(tt, [0, 1300, 1700, 3000], [0.0, 0.30, 0.30, 0.0])
x = np.empty(steps); x[0] = 0.0
noise = rng.standard_normal(steps) * sigma * np.sqrt(h)
for i in range(1, steps):
    x[i] = max(0.0, x[i - 1] + f(x[i - 1], s_path[i - 1]) * h + noise[i])
sub = slice(None, None, 20)  # one point per time unit
sim_x, sim_s = x[sub], s_path[sub]
tip_i = int(np.argmax(sim_x > 1.0))
back_i = tip_i + int(np.argmax(sim_x[tip_i:] < 0.5))
print(f"simulation tips at s={sim_s[tip_i]:.3f}, recovers at s={sim_s[back_i]:.3f}")
xs = pd.Series(sim_x[:tip_i])
res = xs - pd.Series(gaussian_filter1d(xs.values, 30))
sim_ac = res.rolling(200).apply(lambda v: np.corrcoef(v[1:], v[:-1])[0, 1], raw=True)
sim_sd = res.rolling(200).std()
tau_sim_ac = kendalltau(np.arange(sim_ac.notna().sum()), sim_ac.dropna())[0]
print(f"simulated pre-tipping AR1 trend tau={tau_sim_ac:.2f}")

model = dict(params=dict(K=K, n=n, delta=delta, sigma=sigma), x=xg.round(4).tolist(), s=sg.round(5).tolist(),
             V=np.round(V, 5).tolist(), branches=branches, s_lo=s_lo, s_hi=s_hi, theory=theory,
             sim=dict(x=np.round(sim_x, 4).tolist(), s=np.round(sim_s, 5).tolist(), tip=tip_i, back=back_i,
                      ac1=[None if np.isnan(v) else round(v, 4) for v in sim_ac],
                      sd=[None if np.isnan(v) else round(v, 5) for v in sim_sd], tau_ac1=tau_sim_ac))

# ============================================================ Part B: data
px = load_ftse()
r = log_returns(px)
idx_ret = r.mean(axis=1)                         # equal-weighted index
log_idx = idx_ret.cumsum()
rv = idx_ret.rolling(21).std() * np.sqrt(252)
stress = np.log(rv).dropna()                     # state variable for the empirical landscape

# ---- empirical landscape
W, STEP = 504, 21
grid = np.linspace(stress.quantile(0.001) - 0.3, stress.quantile(0.999) + 0.3, 100)
land = []
for e in range(W, len(stress) + 1, STEP):
    w = stress.iloc[e - W:e].values
    p = gaussian_kde(w)(grid)
    U = -np.log(p + 1e-6)
    U = U - U.min()
    # wells = local minima of U with prominence > 0.6 (inside the observed support)
    pk, _ = find_peaks(np.concatenate([[-99], -U, [-99]]), prominence=0.6)
    wells_at = [int(i - 1) for i in pk if U[i - 1] < 5]
    land.append(dict(date=str(stress.index[e - 1].date()), U=np.round(np.minimum(U, 9), 3).tolist(),
                     x=float(stress.iloc[e - 1]), wells=wells_at))
print("empirical landscape frames", len(land), "frames with >=2 wells:", sum(len(l["wells"]) >= 2 for l in land))

# ---- early warning indicators (full series, for the timeline)
BW, RW, CW = 25, 250, 126
def indicators(ret_mat, every=5):
    """ret_mat: (T, N) daily log returns. Returns dict of indicator Series on integer index."""
    idx = ret_mat.mean(1)
    lp = np.cumsum(idx)
    resid = pd.Series(lp - gaussian_filter1d(lp, BW, mode="nearest"))
    ac1 = resid.rolling(RW).corr(resid.shift(1))
    sd = resid.rolling(RW).std()
    T = len(idx)
    pts = np.arange(CW, T + 1, every)
    mc = np.empty(len(pts))
    iu = np.triu_indices(ret_mat.shape[1], 1)
    for k, e in enumerate(pts):
        mc[k] = np.corrcoef(ret_mat[e - CW:e].T)[iu].mean()
    mcs = pd.Series(mc, index=pts - 1).reindex(range(T)).interpolate(limit_area="inside")
    return dict(ac1=ac1, sd=sd, corr=mcs)

R = r.values
full = indicators(R)
ind_dates = r.index
weekly = pd.DataFrame({k: v.values for k, v in full.items()}, index=ind_dates).resample("W-FRI").last()

# ---- event tests with surrogates
TREND, GAP, EDGE, NSUR = 500, 5, 75, 200
def phase_randomise(X, rng):
    """Multivariate phase randomisation: same random phases for every column."""
    T = X.shape[0]
    F = np.fft.rfft(X - X.mean(0), axis=0)
    ph = rng.uniform(0, 2 * np.pi, F.shape[0]); ph[0] = 0
    if T % 2 == 0: ph[-1] = 0
    return np.fft.irfft(F * np.exp(1j * ph)[:, None], n=T, axis=0) + X.mean(0)

def taus(ret_seg):
    ind = indicators(ret_seg, every=5)
    out = {}
    for k, v in ind.items():
        tail = v.iloc[-(TREND + GAP):-GAP] if GAP else v.iloc[-TREND:]
        tail = tail.dropna()
        out[k] = kendalltau(np.arange(len(tail)), tail.values)[0]
    return out

events = []
for key, name, date, kind in EVENTS:
    e = int(np.searchsorted(r.index, pd.Timestamp(date)))
    start = e - (TREND + RW + EDGE)
    seg = R[start:e]
    obs = taus(seg)
    sur = {k: [] for k in obs}
    for _ in range(NSUR):
        t_s = taus(phase_randomise(seg, rng))
        for k in obs: sur[k].append(t_s[k])
    stats = {}
    for k in obs:
        arr = np.array(sur[k])
        stats[k] = dict(tau=float(obs[k]), p=float((1 + (arr >= obs[k]).sum()) / (NSUR + 1)),
                        null=np.round(np.sort(arr), 3).tolist())
    events.append(dict(key=key, name=name, date=date, kind=kind,
                       window=[str(r.index[e - TREND - GAP].date()), str(r.index[e - GAP - 1].date())], stats=stats))
    print(f"{name:28s} " + "  ".join(f"{k}: tau={s['tau']:+.2f} p={s['p']:.3f}" for k, s in stats.items()))

wk_idx = log_idx.resample("W-FRI").last()
out = dict(
    model=model,
    landscape=dict(grid=grid.round(4).tolist(), window=W, frames=land,
                   vol_ticks=[float(np.log(v)) for v in (0.05, 0.1, 0.2, 0.4, 0.8)]),
    series=dict(weeks=[str(d.date()) for d in wk_idx.index],
                index=np.round(np.exp(wk_idx.values) * 100, 2).tolist(),
                stress=np.round(np.log(rv.resample("W-FRI").last()).values, 4).tolist(),
                ac1=[None if np.isnan(v) else round(float(v), 4) for v in weekly["ac1"].values],
                sd=[None if np.isnan(v) else round(float(v), 5) for v in weekly["sd"].values],
                corr=[None if np.isnan(v) else round(float(v), 4) for v in weekly["corr"].values]),
    ews=dict(trend_days=TREND, rolling_window=RW, corr_window=CW, bandwidth=BW, n_surrogates=NSUR, events=events),
)
(OUT / "landscape_ews.json").write_text(json.dumps(out, separators=(",", ":")).replace("NaN", "null"))
print("size MB", (OUT / "landscape_ews.json").stat().st_size / 1e6)
