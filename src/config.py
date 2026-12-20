"""Project settings. Every number that changes a result lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_XLS = ROOT / "data" / "raw" / "default of credit card clients.xls"
SQL_DIR = ROOT / "sql"
OUTPUT_DIR = ROOT / "outputs"

# Official source and the file this project was built and tested on.
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
EXPECTED_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
EXPECTED_ROWS = 30_000
EXPECTED_DEFAULTS = 6_636

SEED = 42
VALID_SHARE = 0.20
TEST_SHARE = 0.20

# Risk appetite: defaulted balance may be at most this share of approved balance.
# Set from the training split only, before any model was fit: approving every training account
# gives a 20.7% defaulted-balance rate, so the budget asks the policy to roughly halve it.
LOSS_BUDGET = 0.10

# Fair-lending screen settings.
AIR_SCREEN = 0.80          # four-fifths screen, see README for the source and its limits
MIN_GROUP_N = 100          # smaller groups are reported but not used to choose a policy
LDA_APPROVAL_TOLERANCE = 0.01  # a fairer candidate may give up at most 1 point of approval rate
