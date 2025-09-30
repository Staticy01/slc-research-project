#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# Get absolute path of the directory containing this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGFILE="${SCRIPT_DIR}/install.log"
# Redirect stdout to LOGFILE; keep stderr on console
exec 1>"${LOGFILE}"

echo "Installation log is being written to ${LOGFILE}." >&2
trap 'echo "Error on line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

# Paths
env_prefix="${SCRIPT_DIR}/miniforge"
ENV_PATH="${SCRIPT_DIR}/conda-env"
REQUIREMENTS="${SCRIPT_DIR}/requirements.txt"

# 1) Ensure conda is available (system or local Miniforge)
if command -v conda >/dev/null 2>&1; then
  echo "→ Found existing conda: $(conda --version)" >&2
else
  echo "→ Installing local Miniforge for conda..." >&2
  # Determine platform and architecture for proper Miniforge installer
  OS="$(uname)"
  ARCH="$(uname -m)"

if [[ "$OS" == "Darwin" ]]; then
  if [[ "$ARCH" == "arm64" ]]; then
    MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh"
  elif [[ "$ARCH" == "x86_64" ]]; then
    MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-x86_64.sh"
  else
    echo "Unsupported macOS architecture: $ARCH" >&2
    exit 1
  fi
elif [[ "$OS" == "Linux" ]]; then
  if [[ "$ARCH" == "x86_64" ]]; then
    MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  elif [[ "$ARCH" == "aarch64" ]]; then
    MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh"
  else
    echo "Unsupported Linux architecture: $ARCH" >&2
    exit 1
  fi
else
  echo "Unsupported OS: $OS" >&2
  exit 1
fi

INSTALLER="/tmp/miniforge.sh"
curl -fsSL "$MINIFORGE_URL" -o "$INSTALLER"
bash "$INSTALLER" -b -u -p "${env_prefix}"
rm -f "$INSTALLER"
export PATH="${env_prefix}/bin:$PATH"
source "${env_prefix}/etc/profile.d/conda.sh"
  export PATH="${env_prefix}/bin:$PATH"
  source "${env_prefix}/etc/profile.d/conda.sh"
fi

# 2) Create or activate conda env with Python 3.10 and pip
if [ ! -d "${ENV_PATH}" ]; then
  echo "→ Creating conda env at ${ENV_PATH} with Python 3.10 and pip..." >&2
  conda create -y -p "${ENV_PATH}" python=3.10 pip
else
  echo "→ Conda env exists; activating." >&2
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PATH}"

if [ ! -d "${ENV_PATH}" ]; then
  echo "→ Creating conda env at ${ENV_PATH} with Python 3.10 and pip..." >&2
  ${CONDA_COMMAND} create -y -p "${ENV_PATH}" python=3.10 pip
else
  echo "→ Conda env exists; activating." >&2
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PATH}"

echo "→ Active Python: $(which python)" >&2

echo "→ Verifying pip in env..." >&2
if ! python -m pip --version >/dev/null 2>&1; then
  echo "→ pip not found; installing pip via conda..." >&2
  conda install -y -p "${ENV_PATH}" pip
fi

# 3) Install Python dependencies
echo "→ Installing Python dependencies..." >&2
# Define PIP command in current env
echo "→ Using pip at: $(which pip)" >&2
pip install --upgrade pip
# Normalize non-ASCII hyphens in requirements
sed -i 's/\xE2\x80\x91/-/g' "${REQUIREMENTS}" || sed -i 's/‑/-/g' "${REQUIREMENTS}"
# Pre-install known-bad pins
pip install --no-cache-dir absl-py==1.4.0 || true
pip install --no-cache-dir cloudpickle==2.2.1 || true
# Bulk install from requirements
pip install --no-cache-dir -r "${REQUIREMENTS}"

echo "→ Python packages installed." >&2

# 4) Run training scripts
# Change to Code/Python so relative paths to Figures/ work (Code/Python/../../Figures)
echo "→ Training Auction Agents..." >&2
pushd "${SCRIPT_DIR}/Code/Python" >/dev/null
python auction/Sorted_Auction_PPO.py
popd >/dev/null

echo "→ Training Pricing Agent..." >&2
pushd "${SCRIPT_DIR}/Code/Python" >/dev/null
python PriorityQueue/Priority_ppo.py
popd >/dev/null

# 5) Ensure TeX Live for LaTeX
echo "→ Checking for pdflatex and bibtex..." >&2
install_tex(){ case "$1" in
  apt-get) sudo apt-get update -qq && sudo apt-get install -y -qq texlive-full ;; 
  yum)    sudo yum install -y texlive-scheme-full ;; 
  dnf)    sudo dnf install -y texlive-scheme-full ;; 
  brew)   brew install --cask mactex-no-gui ;; 
  *)      echo "Ensure TeX Live is installed." >&2;;
esac }
PKG_MGR=""
for m in apt-get yum dnf brew; do command -v $m >/dev/null 2>&1 && PKG_MGR=$m && break; done
for cmd in pdflatex bibtex; do
  if ! command -v $cmd >/dev/null 2>&1; then
    echo "→ $cmd missing; installing TeX Live..." >&2
    install_tex "$PKG_MGR"
    break
  else
    echo "→ Found $cmd at $(command -v $cmd)" >&2
  fi
done

# 6) Compile LaTeX paper
echo "→ Compiling LaTeX paper..." >&2
pushd "${SCRIPT_DIR}/Paper" >/dev/null
LATEX_LOG="latex_compile.log"
for i in 1 2 3 4; do
  pdflatex -interaction=nonstopmode main.tex >>"${LATEX_LOG}" 2>&1
  [ "$i" -eq 2 ] && bibtex main.aux >>"${LATEX_LOG}" 2>&1
done
popd >/dev/null
cp "${SCRIPT_DIR}/Paper/main.pdf" "${SCRIPT_DIR}/JKLewis-Final-Paper.pdf"

echo "→ All done. Final PDF at JKLewis-Final-Paper.pdf" >&2

