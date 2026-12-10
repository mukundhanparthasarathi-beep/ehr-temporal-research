# Model modules

Reserved for a future reviewed migration. The working implementation remains in
`src/models.py`, imported as `src.models`. Do not add `__init__.py` here: a package
would shadow that file and break existing imports. Migrate implementations and
tests together when multiple model modules are actually needed.
