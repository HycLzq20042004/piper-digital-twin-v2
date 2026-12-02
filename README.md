# PiPER Digital Twin v2 (Isaac Sim 6.2 Offline Workstation)

Clean, self-contained, REP-103 (`+X` forward, `+Y` left, `+Z` up, ground `Z=0`) Isaac Sim 6.2 digital twin workspace with modular layered USD scenes and externalized YAML calibration parameters.

## Structure
- `assets/`: Self-contained local assets (`piper.usdc`, `workstation/{stand.usda, geometry.usdc, table.usda, source/}`, `reference/lab_table_v1.usd`).
- `config/rig_config.yaml`: Externalized workstation, dual-arm, 3-camera DC1 intrinsics & nominal extrinsics (`calibrated: false`), lighting, and prop parameters.
- `scenes/`: Modular relative-path USD layers (`workstation_rig.usda`, `dual_piper_rig.usda`, `environment_props.usda`, `main_digital_twin.usda`).
- `scripts/build_workstation_stage.py`: Deterministically rebuilds all 4 layered `.usda` files from `config/rig_config.yaml`.
- `scripts/verify_m1_stage.py`: Read-only headless Isaac Sim 6.2 verifier (path/reference audit, dual-arm Articulation & spacing check, collider check, 60-step physics stability test).
- `gateway/`: Reserved for future FastAPI control gateway.
- `web/`: Reserved for future standalone local web console.

## Commands
```powershell
# Rebuild all layered USD scenes from config/rig_config.yaml
D:\IsaacSim\6.2.0\python.bat scripts\build_workstation_stage.py

# Run read-only headless M1 verification (60 PhysX steps = 0.50 s)
D:\IsaacSim\6.2.0\python.bat scripts\verify_m1_stage.py
```
