# Chapter 3: Physics-Based Simulation (LISFLOOD-FP Pipeline)

## 3.1 Numerical Hydraulic Solver
We deploy **LISFLOOD-FP v8.1.0**, an industry-standard 2D shallow-water hydrodynamic solver developed by the University of Bristol. For urban surface flash flooding, LISFLOOD-FP solves the inertial formulation (acceleration solver) of the 2D Saint-Venant shallow-water equations:

$$\frac{\partial h}{\partial t} + \frac{\partial q_x}{\partial x} + \frac{\partial q_y}{\partial y} = R(t) - I(t)$$

$$\frac{\partial q_x}{\partial t} + g h \frac{\partial (h + z)}{\partial x} + \frac{g n^2 |q_x| q_x}{h^{7/3}} = 0$$

where:
- $h$ is water depth (m)
- $z$ is bed elevation (m)
- $q_x, q_y$ are unit discharge fluxes ($m^2/s$)
- $R(t)$ is rainfall intensity ($m/s$)
- $I(t)$ is infiltration rate ($m/s$)
- $n$ is Manning's roughness coefficient ($s/m^{1/3}$)
- $g$ is gravitational acceleration ($9.81 m/s^2$)

## 3.2 Automated Scenario Generation & Execution
To generate representative training distributions covering return periods from 2 to 100 years:
1. **Latin Hypercube Sampling (LHS):**
   - Implemented via `scipy.stats.qmc.LatinHypercube`.
   - Sampled across:
     - Peak rainfall intensity: $20.0 - 150.0\text{ mm/hr}$
     - Storm duration: $1.0 - 4.0\text{ hours}$
     - Storm skewness ($r$): $0.20 - 0.50$
     - Roughness multiplier: $0.80 - 1.20\times$
     - Infiltration multiplier: $0.70 - 1.30\times$
2. **Dynamic Configuration Generation:**
   - Script `src/simulation/templater.py` generates `.par` control files and uniform rainfall hyetographs.
   - Simulation time: 3.5 hours ($12{,}600\text{ s}$), output save interval: $300\text{ s}$ (5 minutes).
3. **Execution & Benchmarking:**
   - 30 scenarios (5 Tier-0 calibration + 25 Tier-1 production runs) executed with 100% PASS rate.
   - Run time per scenario: **3.4 to 6.8 seconds** utilizing multi-threaded OpenMP CPU acceleration.
   - Total simulated data: 874 full-basin raster time steps saved in compressed `.npz` format in `data/training/thiruvananthapuram_central/`.
