#!/bin/sh
# Reproduces every number of the trade-agreement illustration. About 15 minutes on one core.
set -e
cd "$(dirname "$0")/code"
python 01_membership.py        # needs data/raw/desta_list_of_treaties_02_03_dyads.xlsx
python 02_architecture_2022.py # about 4 minutes
python 03_values_2022.py
python 04_package_holdup.py    # about 5 minutes
python 05_formation.py
python 06_robustness.py        # about 2 minutes
