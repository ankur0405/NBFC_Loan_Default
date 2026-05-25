#!/bin/bash
# setup_ml_gpu.sh
# Apple Silicon (M1/M2) ML environment with GPU-enabled XGBoost

set -e

ENV_NAME="ml-gpu"
PYTHON_VER="3.10"

echo "=== Step 1: Create mamba environment ==="
mamba create -y -n $ENV_NAME python=$PYTHON_VER pip cmake git
echo "Activate the environment: mamba activate $ENV_NAME"
source $(conda info --base)/etc/profile.d/conda.sh
mamba activate $ENV_NAME

echo "=== Step 2: Install core ML/data packages ==="
mamba install -y -c conda-forge numpy pandas scikit-learn scipy matplotlib seaborn jupyterlab ipykernel

echo "=== Step 3: Install deep learning frameworks via pip ==="
pip install tensorflow-macos tensorflow-metal
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu
pip install lightgbm catboost

echo "=== Step 4: Install libomp (OpenMP for XGBoost) ==="
brew install libomp

echo "=== Step 5: Remove any old XGBoost ==="
pip uninstall -y xgboost
mamba uninstall -y xgboost || true

echo "=== Step 6: Build XGBoost from source with Metal GPU ==="
cd $HOME/Tech/Python/NBFC_Loan_Default
if [ ! -d "xgboost" ]; then
    git clone --recursive https://github.com/dmlc/xgboost
fi
cd xgboost
git pull
git submodule update --init --recursive

mkdir -p build && cd build
cmake .. -DUSE_METAL=ON
make -j$(sysctl -n hw.ncpu)

echo "=== Step 7: Install Python package ==="
cd ../python-package
pip install -e .

echo "=== Step 8: Verify Metal GPU backend ==="
python - << EOF
import xgboost as xgb
print("XGBoost version:", xgb.__version__)
dtrain = xgb.DMatrix([[1,2],[3,4]], label=[0,1])
model = xgb.XGBClassifier(tree_method="hist", device="cuda", use_label_encoder=False, eval_metric='logloss')
model.fit([[1,2],[3,4]], [0,1])
print("If you see 'Using Metal backend' above, GPU is active ✅")
EOF

echo "=== Setup Complete ==="
echo "Activate the environment with: conda activate $ENV_NAME"
echo "Use JupyterLab or Notebook and select the ml-gpu kernel."
