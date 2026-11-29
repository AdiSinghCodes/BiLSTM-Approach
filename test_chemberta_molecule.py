"""Convenience root wrapper for test_chemberta_molecule.py"""
import os
import sys

chemberta_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chemberta-testing")
sys.path.insert(0, chemberta_dir)
os.chdir(chemberta_dir)

import test_chemberta_molecule
if __name__ == "__main__":
    test_chemberta_molecule.main()
