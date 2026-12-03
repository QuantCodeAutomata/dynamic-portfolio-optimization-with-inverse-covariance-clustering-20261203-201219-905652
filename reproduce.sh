#!/usr/bin/env bash
# Reproduction entry point for the ICC-PO replication.
#
# Runs the unit test suite covering the shared ICC-PO library (src/):
# ICC temporal clustering (Sec. 3.1), TMFG-LoGo sparse covariance (Sec. 3.2),
# and SLS/CLA portfolio construction (Sec. 3.3).
#
# The exp.exp1 .. exp.exp6 experiment drivers referenced in README.md were
# not completed in this replication; see results/RESULTS.md, "Not
# reproduced", for what remains to be run and the commands that would run
# it once written.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python -m pytest -m "not market_data"
