"""Live inference (F4): features for one issue time at a time, trained-model loading, blend and fallbacks.

Built on the same functions as the offline pipeline (features.dataset.build, features.aia.build_features),
so a live forecast and the stored test predictions come from the same code (checked by the X7 parity
variant in scripts/live/x7_stress.py).
"""
