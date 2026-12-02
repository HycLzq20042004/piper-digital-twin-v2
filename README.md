# PiPER Digital Twin v2 (Isaac Sim 6.2 — Cobot Magic Tracer2 Offline Workstation)

Clean, self-contained, REP-103 (`+X` forward, `+Y` left, `+Z` up, ground `Z=0`) Isaac Sim 6.2 digital twin workspace featuring the official AgileX Cobot Magic Tracer2 mobile chassis (parked with `fix_base=True`, stripped of redundant master/old arms), dual full-physics PiPER follower arms (`assets/piper.usdc`) mounted at exact 1:1 OEM coordinates `(+0.23875, ±0.300, +0.775)`, lift/tilt front camera stand, and a front work table with physics test props.

## Structure
- `assets/piper.usdc`: Verified full-physics PiPER arm asset (SHA256 `dc5a57e1348e0f43...`).
- `assets/workstation/cobot_magic_tracer2_body.usd`: Self-contained binary USD converted from official `mobile_aloha_sim@v2.0.0:aloha_tracer2_dabai_dark.urdf` (4 arms stripped, zero dependency on `assets/upstream_official/`).
- `config/rig_config.yaml`: Externalized chassis, camera lift/pitch, dual-arm 1:1 mounts, 3-camera DC1 intrinsics & nominal extrinsics (`calibrated: false`), front work table, lighting, and prop parameters.
- `scenes/`: Modular relative-path USD layers (`workstation_rig.usda`, `dual_piper_rig.usda`, `environment_props.usda`, `main_digital_twin.usda`).
- `scripts/convert_official_chassis.py`: Re-runnable headless URDF-to-USD converter producing `assets/workstation/cobot_magic_tracer2_body.usd`.
- `scripts/build_workstation_stage.py`: Deterministically rebuilds all 4 layered `.usda` files from `config/rig_config.yaml`.
- `scripts/verify_m1_stage.py`: Read-only headless Isaac Sim 6.2 verifier (path/reference audit, standalone chassis check, dual-arm 1:1 coords & Articulation check, 46-collider & clearance check, 60-step physics stability test).
- `gateway/`: Reserved for future FastAPI control gateway.
- `web/`: Reserved for future standalone local web console.

## Commands
```powershell
# (Optional) Re-convert stripped official Cobot Magic Tracer2 chassis to self-contained USD
D:\IsaacSim\6.2.0\python.bat scripts\convert_official_chassis.py

# Rebuild all layered USD scenes from config/rig_config.yaml
D:\IsaacSim\6.2.0\python.bat scripts\build_workstation_stage.py

# Run read-only headless M1.5 verification (60 PhysX steps = 0.50 s)
D:\IsaacSim\6.2.0\python.bat scripts\verify_m1_stage.py
```
