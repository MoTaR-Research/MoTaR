"""Regenerate every figure and table of the paper from ../results.

Usage: python build_all.py
Environment overrides: MOTAR_RESULTS, MOTAR_FIGURES, MOTAR_TABLES, TIMES_NEW_ROMAN (path to Times New Roman.ttf).
"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
jobs = ["tables", *sorted(p.stem for p in here.glob("fig_*.py"))]
running = [(j, subprocess.Popen([sys.executable, str(here / f"{j}.py")], cwd=here)) for j in jobs]
failed = [j for j, p in running if p.wait()]
sys.exit(f"failed: {failed}" if failed else 0)
