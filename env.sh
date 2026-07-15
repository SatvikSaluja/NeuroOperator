unset DISPLAY
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/neuroop-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/.local"
SIM=${SIM:-../hnn-core/venv/bin/python}
ML=${ML:-../Learn/pop/bin/python}
