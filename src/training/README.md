# Training modules

Extension point for future training loops, checkpoint selection, and orchestration.
Current entry points remain in `src/train.py` and `src/experiments.py`.
Keep configuration explicit, retain CPU support, record seeds, and select models
using validation data only. Save new experiments to separate output directories.
