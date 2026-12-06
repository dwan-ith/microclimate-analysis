@echo off
echo ==========================================
echo  Bengaluru Microclimate ML
echo ==========================================
echo.

echo [Step 1/3] Installing dependencies...
pip install -r requirements.txt
echo.

echo [Step 2/3] Training model + generating outputs...
python train_model.py
echo.

echo [Step 3/3] Launching dashboard...
echo  Open http://localhost:5000 in your browser
echo.
python app.py
pause
