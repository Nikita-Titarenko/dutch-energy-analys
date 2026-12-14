# Dutch Energy Forecasting (PyTorch)

## Structure

```text
energy-forecasting/
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
├── notebooks/
├── src/
│   └── energy_forecast/
│       ├── config.py
│       ├── data/
│       ├── features/
│       ├── models/
│       ├── pipelines/
│       └── utils/
├── tests/
├── artifacts/
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
python src/forecast.py
```

```bash
python src/forecast.py --epochs 150 --batch-size 2048 --learning-rate 0.0007
```

## Tests

```bash
python -m pytest -q
```

## Outputs

All artifacts are saved to `artifacts/`:

- `metrics.json`
- `next_year_predictions.csv`
- `pytorch_energy_model.pt`
- `scaler_stats.npz`
- `feature_columns.json`
