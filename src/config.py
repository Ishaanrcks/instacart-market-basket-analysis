"""Project-wide settings shared by every notebook and the dashboard."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
ON_KAGGLE = Path('/kaggle/input').exists()


def _find_kaggle_data(root=Path('/kaggle/input')):
    """Kaggle mounts the competition data read-only under /kaggle/input (sometimes as .csv.zip)."""
    for path in sorted(root.rglob('orders.csv*')):
        return path.parent
    raise FileNotFoundError('Add the "Instacart Market Basket Analysis" data to this Kaggle notebook (+ Add Input).')


# folder holding the Kaggle CSVs (instacart-market-basket-analysis)
DATA_DIR = Path(os.environ.get('INSTACART_DATA_DIR') or (_find_kaggle_data() if ON_KAGGLE else PROJECT_DIR / 'data'))
# features, predictions and model results written by the notebooks (Kaggle input is read-only)
OUTPUT_DIR = Path('/kaggle/working/outputs') if ON_KAGGLE and 'INSTACART_DATA_DIR' not in os.environ else DATA_DIR / 'outputs'
PLOTS_DIR = Path(os.environ.get('INSTACART_PLOTS_DIR') or
                 (Path('/kaggle/working/plots') if ON_KAGGLE else PROJECT_DIR / 'plots'))

# Share of customers to load. 0.15 (~31k customers) keeps the heaviest notebook (07) under ~4 GB,
# which suits an 8 GB laptop; use 1.0 for the full dataset on a machine with 32 GB+.
# Kaggle notebooks have ~30 GB of RAM, so they can use half the customers.
SAMPLE_FRAC = float(os.environ.get('INSTACART_SAMPLE_FRAC', 0.5 if ON_KAGGLE else 0.15))

RANDOM_STATE = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
