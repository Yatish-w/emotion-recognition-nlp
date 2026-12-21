"""
Pytest configuration shared across all test modules.

Adds the project root to sys.path so that imports like
`from config import ...` and `from data.prepare import ...` resolve
without requiring an installed package.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
