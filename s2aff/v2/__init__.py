"""Offline neural ROR matching. Legacy S2AFF and TIMO remain independent."""

TAU = 0.5
LOW = 0.02
HIGH = 0.98
SEED = 20261216
CARD_TOKENS = 64
LIST_SIZES = (8, 12, 16, 24)

# The cascade uses the constants above. Importing this module keeps torch and Transformers lazy.
from .api import S2AFFV2 as S2AFFV2
