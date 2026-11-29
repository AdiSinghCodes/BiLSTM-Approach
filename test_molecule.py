"""Convenience wrapper to run test_molecule.py from the root workspace directory."""
import os
import sys

# Add Skeleton_Code to path and run
skeleton_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Skeleton_Code")
sys.path.insert(0, skeleton_dir)
os.chdir(skeleton_dir)

import test_molecule
if __name__ == "__main__":
    test_molecule.main()
