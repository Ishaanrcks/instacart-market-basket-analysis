"""
Combine src/ + every numbered notebook in notebooks/ into one self-contained Kaggle notebook.

Run from the project folder after changing any notebook or src/ file:
    python tools/build_kaggle_notebook.py

To finish a run that stopped part-way, build a notebook with only the remaining parts, e.g.:
    python tools/build_kaggle_notebook.py --parts 10 11
"""
import argparse
from pathlib import Path

import nbformat

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((PROJECT / 'notebooks').glob('[0-9][0-9] *.ipynb'))
N = len(NOTEBOOKS)
parser = argparse.ArgumentParser()
parser.add_argument('--parts', type=int, nargs='+', default=list(range(1, N + 1)), help=f'part numbers to include (1-{N})')
args = parser.parse_args()
PARTS = sorted(set(args.parts))
FULL = PARTS == list(range(1, N + 1))
OUT = PROJECT / 'kaggle' / ('instacart_full_analysis.ipynb' if FULL else
                            f"instacart_parts_{'_'.join(map(str, PARTS))}.ipynb")
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell


def strip_src_imports(text):
    keep = []
    for line in text.split('\n'):
        if line.startswith('from src') or line.strip() in ('import sys', "sys.path.insert(0, '..')"):
            continue
        keep.append(line)
    return '\n'.join(keep).strip('\n')


def notebook_cells(path):
    """Cells of a notebook with the src/ imports removed (the shared code is inlined instead)."""
    out = []
    for c in nbformat.read(path, as_version=4).cells:
        if c.cell_type == 'markdown':
            out.append(md(c.source))
        elif strip_src_imports(c.source):
            out.append(code(strip_src_imports(c.source)))
    return out


PARTIAL_INTRO = f"""# Instacart Market Basket Analysis: parts {', '.join(map(str, PARTS))} (Kaggle edition)

This notebook runs only **part{'s' if len(PARTS) > 1 else ''} {', '.join(map(str, PARTS))} of {N}** of the complete analysis,
for finishing a run of `instacart_full_analysis.ipynb` that stopped part-way. Each part loads the raw data itself,
so it does not need anything from the earlier parts. It uses the same settings and the same customers.

### How to run on Kaggle
1. **+ Add Input** → *Datasets* → **Instacart Market Basket Analysis** (psparks), the same data as the full run.
2. **Settings** → turn **Internet on** (needed to install a few libraries) → Accelerator: **None** (a CPU is enough).
3. Click **Save Version → Save & Run All**, and download the version's **Output** when it finishes."""

cells = [md(PARTIAL_INTRO)] if not FULL else [md("""# Instacart Market Basket Analysis: complete analysis (Kaggle edition)

One notebook that runs the whole project: customer behaviour, market baskets, segmentation, product embeddings,
next-order timing and churn, reorder prediction (with honest evaluation and SHAP), a GRU sequence model,
a recommender, other next-order predictions, and the data for the dashboard.

### How to run on Kaggle
1. **+ Add Input** → *Datasets* → **Instacart Market Basket Analysis** (psparks), or any dataset with the same CSV files.
2. **Settings** → turn **Internet on** (needed to install a few libraries) → Accelerator: **None** (a CPU is enough).
3. Click **Save Version → Save & Run All**. It runs in the background (about 2 hours with the default
   50% sample) and you can close the browser.
4. When it finishes, open the version → **Output**. Every chart is in `plots/`, and every result table,
   prediction and model is in `outputs/`.

**Sample size:** `SAMPLE_FRAC` in the settings cell below. 0.5 = half the customers (default, ~100k customers,
fits easily in Kaggle's ~30 GB of RAM). 1.0 = everyone (slower; needed only for a real competition submission).

**Dashboard:** download `dashboard_data.zip` from the version's **Output** tab, unzip it into the project's
`data/outputs/` folder and run `streamlit run app/streamlit_app.py` on your own computer. It only reads these
result files, so it runs fine on 8 GB.""")]

cells.append(md('## Setup: install missing libraries'))
cells.append(code("""import importlib.util, os, subprocess, sys, warnings

# Keep the output clean on Kaggle:
# - TensorFlow prints "Could not find cuda drivers" / absl log lines on a CPU machine
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('GRPC_VERBOSITY', 'ERROR')
# - Kaggle's Jupyter (Python 3.13) raises a utcnow() DeprecationWarning for every message it sends,
#   which floods the output if any library switches DeprecationWarnings on
JUPYTER_MODULES = r'(jupyter_client|ipykernel|zmq|traitlets)'
warnings.filterwarnings('ignore', category=DeprecationWarning, module=JUPYTER_MODULES)

needed = {'lightgbm': 'lightgbm', 'xgboost': 'xgboost', 'catboost': 'catboost', 'optuna': 'optuna', 'shap': 'shap',
          'gensim': 'gensim', 'lifelines': 'lifelines', 'implicit': 'implicit', 'mlxtend': 'mlxtend',
          'networkx': 'networkx', 'pyarrow': 'pyarrow', 'keras': 'tensorflow'}
missing = sorted({pkg for mod, pkg in needed.items() if importlib.util.find_spec(mod) is None})
if missing:
    print('Installing', missing)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
else:
    print('All libraries already installed')"""))

config_src = (PROJECT / 'src' / 'config.py').read_text()
config_src = config_src.replace("PROJECT_DIR = Path(__file__).resolve().parents[1]", "PROJECT_DIR = Path.cwd()")
config_src = strip_src_imports(config_src)
cells.append(md("""## Settings and shared code

This is the project's `src/` package, written out here so the notebook needs no other files.
Change `SAMPLE_FRAC` here if you want more or fewer customers."""))
cells.append(code(config_src + """

import types
config = types.SimpleNamespace(DATA_DIR=DATA_DIR, OUTPUT_DIR=OUTPUT_DIR, PLOTS_DIR=PLOTS_DIR, SAMPLE_FRAC=SAMPLE_FRAC,
                               RANDOM_STATE=RANDOM_STATE, ON_KAGGLE=ON_KAGGLE, PROJECT_DIR=PROJECT_DIR)
print(f'Data: {DATA_DIR}\\nOutputs: {OUTPUT_DIR}\\nPlots: {PLOTS_DIR}\\nSample: {SAMPLE_FRAC:.0%} of customers')"""))
for module in ['utils', 'features', 'evaluation']:
    cells.append(code(f'# ---- src/{module}.py\n' + strip_src_imports((PROJECT / 'src' / f'{module}.py').read_text())))

cells.append(code("""import gc


def cleanup():
    \"\"\"Runs between parts: frees each part's data and restores any shared name a part reused
    (e.g. part 1 defines its own `score` helper).\"\"\"
    for name in [k for k in list(globals()) if not k.startswith('_') and k not in _SHARED]:
        del globals()[name]
    globals().update(_SHARED)
    # put the Jupyter warning filter back in first place, in case a library added an 'always' rule ahead of it
    warnings.filterwarnings('ignore', category=DeprecationWarning, module=JUPYTER_MODULES)
    if 'keras' in sys.modules:  # don't import TensorFlow just to clear it
        try:
            sys.modules['keras'].backend.clear_session()
        except Exception:
            pass
    import matplotlib.pyplot as plt
    plt.close('all')
    gc.collect()


# snapshot of the shared code (taken last, so it includes cleanup itself)
_SHARED = {k: v for k, v in globals().items() if not k.startswith('_')}"""))

for i, src in enumerate(NOTEBOOKS, start=1):
    if i not in PARTS:
        continue
    part = notebook_cells(src)
    if i != PARTS[0]:
        cells.append(code('cleanup()  # free memory from the previous part'))
    cells.append(md(f'---\n# Part {i} of {N}'))
    cells.extend(part)

cells.append(md("""---
# Done

Every chart is saved in `plots/` and every table, prediction and model in `outputs/`
(on Kaggle: the version's **Output** tab). Each part above ends with a **Business takeaways** section summarising
what the numbers mean."""))
cells.append(code("""for folder in [config.OUTPUT_DIR, config.PLOTS_DIR]:
    files = sorted(p.name for p in folder.rglob('*') if p.is_file())
    print(f'{folder} ({len(files)} files):', ', '.join(files))"""))
cells.append(md("""### Files for the dashboard

Only the files the dashboard reads, in one small zip (the full `outputs/` folder is much bigger).
Download `dashboard_data.zip` and unzip it into the project's `data/outputs/` folder."""))
cells.append(code("""import zipfile

DASHBOARD_FILES = [
    'products', 'rfm', 'user_segments', 'segment_profiles', 'next_order_predictions', 'churn_deciles',
    'timing_churn_results', 'basket_predictions', 'reorder_model_results', 'shap_importance', 'sequence_results',
    'recommendations', 'recommender_results', 'other_predictions', 'user_history', 'product_embeddings',
    'basket_rules_product', 'basket_rules_aisle', 'basket_rules_department',
    'dashboard_orders_by_time', 'dashboard_departments', 'dashboard_aisles', 'dashboard_top_products',
    'dashboard_habit_curve', 'dashboard_order_gaps', 'dashboard_basket_sizes',
]
zip_path = config.OUTPUT_DIR.parent / 'dashboard_data.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in [f'{n}.parquet' for n in DASHBOARD_FILES] + ['dashboard_kpis.json', 'models/reorder_config.json']:
        path = config.OUTPUT_DIR / name
        if path.exists():
            z.write(path, name)
        else:
            print('Missing (that dashboard section will be empty):', name)
print(f'Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)')"""))

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT)
print(f'Wrote {OUT} ({len(cells)} cells)')
