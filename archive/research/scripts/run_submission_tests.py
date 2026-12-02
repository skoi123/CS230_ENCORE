"""Run the core synthetic suite without optional AWS/extraction dependencies."""
import argparse
from pathlib import Path
import unittest

from make_submission import TESTS

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list',action='store_true',help='Print selected test modules without importing them')
    args=parser.parse_args()
    if args.list:
        print('\n'.join(TESTS))
        return
    suite=unittest.TestSuite()
    for pattern in TESTS:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
