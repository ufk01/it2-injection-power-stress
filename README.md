# it2-injection-power-stress

An Interval Type-2 Fuzzy Logic (IT2) project that performs electrical stress analysis on an injection molding machine based on current, voltage, harmonic, and power factor data. It focuses on comparing specialized type-reduction methods for Type-1 fuzzy sets against standard approaches.

## Installation

### 1. Create and Activate Virtual Environment

```powershell
python -m venv env
env\Scripts\activate
```

### 2. Install Required Packages

```powershell
python -m pip install -r requirements.txt
python -m pip download -r requirements.txt -d offline_pkgs
python -m pip install --no-index --find-links=offline_pkgs -r requirements.txt
python -m pip uninstall -y -r requirements.txt
```