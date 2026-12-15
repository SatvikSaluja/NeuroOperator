unset DISPLAY
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/neuroop-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/.local"
if [ -x "$PWD/.venv/bin/python" ]; then
  SIM=${SIM:-"$PWD/.venv/bin/python"}
  ML=${ML:-"$PWD/.venv/bin/python"}
fi
SIM=${SIM:-../hnn-core/venv/bin/python}
ML=${ML:-../Learn/pop/bin/python}
