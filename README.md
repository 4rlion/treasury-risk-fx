# Treasury Risk FX Simulation - Synthetic Data Generator

A high-fidelity synthetic data generator for modeling Foreign Exchange (FX) exposure, hedging behaviors, and stress-test scenarios using GARCH and Poisson processes.

## 💻 How to Run This Project Locally (Terminal Commands)

To run this pipeline on your own VS Code terminal, follow these exact steps:

**1. Set up your Python Virtual Environment (Windows PowerShell):**
This keeps our project packages separate from your main computer.
```bash
python -m venv venv
.\venv\Scripts\activate
```

**2. Install Required Dependencies:**
```bash
pip install -r requirements.txt
```

**3. Run Data Generator** 
```bash
python scripts/fx_generator.py
```

**4. Run Data QA Auditor**
```bash
python scripts/data_qa.py
```
