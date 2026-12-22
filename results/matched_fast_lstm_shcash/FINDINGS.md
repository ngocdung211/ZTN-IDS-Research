# Matched Fast-LSTM and SH-CASH Experiment Findings

*(Auto-generated summary from saved run CSVs; no claims of statistical significance from 3 seeds.)*

## Q1. Does Fast-FNN retain its advantage when LSTM receives identical optimization, selective rule, and loss?

- **s5a_cicids1pct**: `Fast-FNN + Focal` Macro-F1 `97.37%` (`0.236 ms/obs`, upd `4.68/100`) vs `Fast-LSTM + Focal` `97.64%` (`0.234 ms/obs`, upd `4.30/100`).
- **s5b_hf_cicids2017**: `Fast-FNN + Focal` Macro-F1 `98.61%` (`0.206 ms/obs`, upd `2.97/100`) vs `Fast-LSTM + Focal` `98.46%` (`0.220 ms/obs`, upd `3.29/100`).
- **s5c_oracle_rf**: `Fast-FNN + Focal` Macro-F1 `92.43%` (`0.357 ms/obs`, upd `11.28/100`) vs `Fast-LSTM + Focal` `89.01%` (`0.395 ms/obs`, upd `13.60/100`).

### Full-Week Stride-1 Scalability (single seed=42, reported separately)
- `Online LSTM`: Macro-F1 `99.88%`, Recall `99.79%`, FPR `0.05%`, `1.901 ms/obs` (`525 obs/s`), RSS `1311 MB`, `<0.50ms=False`.
- `Fast-LSTM + Focal`: Macro-F1 `99.86%`, Recall `99.76%`, FPR `0.06%`, `0.162 ms/obs` (`6,120 obs/s`), RSS `1312 MB`, `<0.50ms=True`.
- `Fast-LSTM`: Macro-F1 `99.84%`, Recall `99.72%`, FPR `0.06%`, `0.158 ms/obs` (`6,252 obs/s`), RSS `1310 MB`, `<0.50ms=True`.
- `Fast-FNN + Focal`: Macro-F1 `99.84%`, Recall `99.73%`, FPR `0.07%`, `0.155 ms/obs` (`6,392 obs/s`), RSS `1342 MB`, `<0.50ms=True`.
- `Fast-FNN`: Macro-F1 `99.84%`, Recall `99.70%`, FPR `0.06%`, `0.155 ms/obs` (`6,400 obs/s`), RSS `1313 MB`, `<0.50ms=True`.
- `Compact SH-CASH`: Macro-F1 `99.71%`, Recall `99.33%`, FPR `0.06%`, `0.119 ms/obs` (`8,308 obs/s`), RSS `1294 MB`, `<0.50ms=True`.
- `ARF-3`: Macro-F1 `98.64%`, Recall `97.49%`, FPR `0.52%`, `0.057 ms/obs` (`16,969 obs/s`), RSS `1235 MB`, `<0.50ms=True`.

## Q2. Does candidate switching improve Macro-F1 beyond the best standalone? Does prediction pooling help more?

- **Compact SH-CASH**: vs pool hindsight-best `-4.08 pp` (W/T/L=2/0/19), vs all-standalone best `-4.82 pp`, vs best `<0.50ms` standalone `+6.48 pp`, mean cost `0.432 ms/obs`.
- **Expanded SH-CASH**: vs pool hindsight-best `-1.29 pp` (W/T/L=4/0/17), vs all-standalone best `-1.29 pp`, vs best `<0.50ms` standalone `+10.02 pp`, mean cost `1.370 ms/obs`.
- **Expanded SH-CASH (No Reselect)**: vs pool hindsight-best `-0.77 pp` (W/T/L=0/0/21), vs all-standalone best `-0.77 pp`, vs best `<0.50ms` standalone `+10.53 pp`, mean cost `0.887 ms/obs`.
- **SH-CASH (Hybrid Ref, 8ep)**: vs pool hindsight-best `-4.77 pp` (W/T/L=1/0/20), vs all-standalone best `-4.84 pp`, vs best `<0.50ms` standalone `+6.46 pp`, mean cost `1.166 ms/obs`.
- **SH-CASH (Trees Ref)**: vs pool hindsight-best `+4.54 pp` (W/T/L=15/0/6), vs all-standalone best `-9.05 pp`, vs best `<0.50ms` standalone `+2.25 pp`, mean cost `0.182 ms/obs`.
- **Weighted Voting (Compact)**: vs pool hindsight-best `-0.48 pp` (W/T/L=5/0/16), vs all-standalone best `-1.23 pp`, vs best `<0.50ms` standalone `+10.07 pp`, mean cost `1.127 ms/obs`.

## Output Files
- `manifest.json` — commit, diff stat, environment, hardware, configs, Binary Macro-F1 convention
- `validation_report.json` — FastLSTMMirror parity, skip/trigger, causality, and reproduction checks
- `expA/raw.csv`, `expA/summary.csv`, `expA/paired_diffs.csv`, `expA/lstm_warmstart_loss.csv`, `expA/traces/*.npz`
- `expB/scalability_raw.csv`, `expB/telemetry.jsonl`
- `expC/strategies_raw.csv`, `expC/standalone_synth_raw.csv`, `expC/summary.csv`, `expC/paired_gaps.csv`, `expC/telemetry.jsonl`, `expC/traces/*.npz`
- `figures/*.{pdf,png}`
