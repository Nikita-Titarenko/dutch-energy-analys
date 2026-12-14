# Copilot Instructions

## Project Guidelines
- не пишіть коментарі у коді
- пишіть clean, maintainable код
- розділяйте проєкти на різні файли та папки, щоб виконувати сінгл респонсібіліті принцип, щоб структура виглядали приблизно як
energy-forecasting/
├── configs/
│   ├── train.yaml
│   └── inference.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
├── notebooks/
│   ├── 01_eda_dutch_energy.ipynb
│   └── 02_model_experiments.ipynb
├── src/
│   └── energy_forecast/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── ingest.py
│       │   ├── preprocessing.py
│       │   └── dataset.py
│       ├── features/
│       │   ├── __init__.py
│       │   └── builder.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baseline.py
│       │   └── mlp.py
│       ├── pipelines/
│       │   ├── __init__.py
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   └── predict.py
│       └── utils/
│           ├── __init__.py
│           ├── logging.py
│           └── seed.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_features.py
│   └── test_model.py
├── artifacts/
├── .gitignore
├── pyproject.toml
└── README.md
- пишіть продакшен код
- замість apply використовуйте vectorized операції
замість того, щоб писати groupby 10 разів, пишіть groupby тільки раз і робіть ngroup