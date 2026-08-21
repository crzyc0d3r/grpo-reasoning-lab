"""Make the repo root importable so ``import grpo_reasoning`` works under pytest
regardless of the working directory it is invoked from.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
