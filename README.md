# Blender Soup Heating Model

This project models soup heating in a high-power blender via blade-induced
mechanical dissipation.

![Blender soup heating output](figure.png)

## Physics
The model solves:

    m c dT/dt = P_diss - h A (T - T_ambient)

where dissipation efficiency depends on blade size, RPM, and viscosity.

## Run

```bash
pip install -r requirements.txt
python main.py
```

## Tests

```bash
pip install -r requirements.txt
pytest
```
