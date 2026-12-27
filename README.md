# FuelPro AI — AI-Powered Fuel Station Management & Intelligent Vehicle Surveillance System

## Windows Quickstart

### Backend Setup (PowerShell)
```powershell
cd fuelpro-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Setup (New PowerShell Window)
```powershell
cd fuelpro-ai\frontend
npm install
npm run dev
```
