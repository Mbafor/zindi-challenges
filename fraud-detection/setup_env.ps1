# Step 1: create a separate Python just for this project (outside OneDrive)
$venv = "C:\Users\mbafo\zindi-venv"
Write-Host "Creating virtual environment at $venv ..." -ForegroundColor Cyan
python -m venv $venv

# Step 2: install the libraries the pipeline needs
#   pandas/pyarrow = tables and fast file format, scipy/scikit-learn = maths + cross-validation,
#   lightgbm/xgboost/catboost = the three gradient-boosted tree models we blend
Write-Host "Installing packages (this takes a few minutes) ..." -ForegroundColor Cyan
& "$venv\Scripts\python.exe" -m pip install --upgrade pip
& "$venv\Scripts\python.exe" -m pip install pandas pyarrow scipy scikit-learn lightgbm xgboost catboost psutil

Write-Host "Checking versions ..." -ForegroundColor Cyan
& "$venv\Scripts\python.exe" -c "import pandas, sklearn, lightgbm, xgboost, catboost; print('pandas', pandas.__version__, '| sklearn', sklearn.__version__, '| lightgbm', lightgbm.__version__, '| xgboost', xgboost.__version__, '| catboost', catboost.__version__)"
Write-Host "SETUP DONE" -ForegroundColor Green
