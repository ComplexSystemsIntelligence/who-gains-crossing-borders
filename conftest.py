"""Makes the collabpremium package importable when the tests are run from this folder."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
