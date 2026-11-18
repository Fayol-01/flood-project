# AI-Driven Urban Flood and Traffic Risk Simulation System

B.Tech CSE Final-Year Project · Team of 4 · Phase II

A physics-informed neural surrogate model running on 2D hydrodynamic simulation (LISFLOOD-FP), generating flood depth, road danger scores, vehicle-specific passability, and emergency access routing in seconds.

## Directory Structure
- `config/`: Study area, vehicle disruption, land cover roughness, and simulation configs.
- `src/`: Core implementation modules (data, simulation, surrogate, uncertainty, road_risk, emergency, planning, service).
- `data/`: Raw and processed spatial datasets (tracked with DVC).
- `simulations/`: LISFLOOD-FP scenario setups and solver outputs.
- `docs/`: Implementation plan, environment setup, and architecture decision records (ADRs).
- `scripts/`: CLI pipelines for data preparation, solver runners, training, and verification.
