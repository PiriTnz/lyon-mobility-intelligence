#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export TCL_MODE=local
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec "${TCL_PYTHON:-python3}" -m streamlit run dashboard.py --server.address=127.0.0.1 "$@"
