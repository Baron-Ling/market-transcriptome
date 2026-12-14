# The Market Transcriptome

**[Live interactive 3D site →](https://baron-ling.github.io/market-transcriptome/)**

Reading stock markets with the tools of systems biology. A returns matrix of stocks × days has the same shape as a gene expression matrix of genes × timepoints, so the standard bioinformatics and systems biology toolkit applies directly:

| Systems biology | Market |
|---|---|
| Gene | Stock |
| Expression level | Realised volatility as log2 fold change vs its own median; drawdown below the 52-week high |
| Library-size normalisation | Removing the market mode (each stock's exposure to the whole market) |
| Co-expression module (WGCNA) | Cluster of stocks that move together after normalisation |
| GO / pathway enrichment | Hypergeometric test for sector over-representation |
| Autoactivating gene, Hill kinetics | Leverage feedback: distress forces selling, which creates more distress |
| Waddington landscape | Potential of market states; valleys are regimes |
| Critical slowing down | Rising autocorrelation and variance before a transition, if it is a bifurcation |
| Differential expression, volcano plot | Event study: abnormal returns vs a calm baseline, FDR-controlled |

## Results

- **Modules:** clustering market-normalised correlations recovers 7 co-expression modules from FTSE 100 prices alone (defensives, UK domestic cyclicals, quality industrials, media and telecom, banks and insurers, commodities and growth trusts, aerospace and defence). 6 of 7 are significantly enriched for one sector (BH FDR < 0.1).
- **Crises collapse the modules:** rolling mean pairwise correlation peaks at 0.57 (median 0.29). Module integrity (modularity of the 7-module partition) falls as correlation rises (r = -0.75).
- **Early warning signals:** across 5 events × 3 indicators, each tested against 200 multivariate phase-randomised surrogates, 1 of 15 tests reaches p < 0.05 and none survives BH correction. The bistable model shows strong critical slowing down (Kendall's tau = 0.80 before the tip). These crises look noise-driven or shock-driven at index level, not like slow bifurcations.
- **Differential screen:** after market normalisation, 637 of 1,455 NASDAQ stocks moved significantly differently from the market in the COVID crash (326 up, 311 down, FDR 5%). A biotech-heavy module is enriched for upregulation (q ≈ 1e-6).

## Layout

```
pipeline/
  common.py                 data loading, sector map, event list, BH-FDR
  01_atlas_network.py       expression atlas, modules, enrichment, rolling co-expression networks
  02_landscape_ews.py       bistable model, Waddington landscapes, early warning signals with surrogates
  03_volcano.py             differential expression screen on 1,455 NASDAQ stocks
data_raw/                   input prices (skfolio-datasets) and S&P 500 sector list (datasets/s-and-p-500-companies)
data_out/                   JSON produced by the pipeline
web/index.html              the 3D site (three.js r147); web/data/ holds copies of data_out
```

## Run it

```bash
pip install -r requirements.txt
cd pipeline
python 01_atlas_network.py && python 02_landscape_ews.py && python 03_volcano.py
cp ../data_out/atlas_network.json ../web/data/atlas.json
cp ../data_out/landscape_ews.json ../web/data/landscape.json
cp ../data_out/volcano.json ../web/data/volcano.json
cd ../web && python -m http.server 8000   # open http://localhost:8000
```

The whole pipeline runs in under 30 seconds on a laptop. Raw data sources:
- https://github.com/skfolio/skfolio-datasets (`ftse100_dataset.csv.gz`, `nasdaq_dataset.csv.gz`)
- https://github.com/datasets/s-and-p-500-companies (`constituents.csv`)

## Limitations

- Survivorship: both universes are today's constituents, so failed stocks are missing.
- Returns are heavy-tailed, so the screen's z-test overstates significance in the tails; the ranking is more reliable than the p-values.
- Five events cannot rule critical slowing down in or out in general.
- The bistable model is a mechanism sketch, not a fitted model of any market.

## License

MIT, see [LICENSE](LICENSE).
