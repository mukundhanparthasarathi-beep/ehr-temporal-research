# Data modules

Extension point for future loaders, validation, and preprocessing. Current code
remains in `src/dataset.py` and `src/generate_data.py`; their imports are unchanged.
Keep datasets in the ignored root `data/` directory, not alongside source code.
Use synthetic fixtures and patient/donor-separated splits in tests.
