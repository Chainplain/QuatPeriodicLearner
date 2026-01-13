# QuatPeriodicLearner

A Python project for phase-based Gaussian Process Regression (GPR) and quaternion signal analysis, with visualization of results. This project is designed for advanced time-series and orientation data analysis, especially for signals with periodic or oscillatory behavior.

## Features

- **Phase-based GPR**: Implements phase-based Gaussian Process Regression for periodic signals (see `phase_based_GPR_updated.py`).
- **Quaternion Oscillation Analysis**: Loads quaternion and acceleration data, estimates frequency, phase, and smooths quaternion components (see `quatOscGPR.py`).
- **Visualization**: Automatically generates and saves plots of key results to the `plots/` directory.

## Requirements

All dependencies are listed in `requirements.txt`:

```
matplotlib==3.10.8
pandas==2.3.3
numpy==2.3.5
scipy==1.16.3
sympy==1.14.0
```

Install them with:

```
pip install -r requirements.txt
```

## Usage

1. Place your data files in the `data/` directory (see example files: `acc_z_0730.txt`, `qw_0730_list.txt`, etc.).
2. Run the main analysis script:

```
python quatOscGPR.py
```

3. Output plots will be saved in the `plots/` directory as `.svg` and `.png` files.

## Output Plots

The following plots are generated and saved in `plots/`:

### Quaternion Components vs Time
<p align="center">
  <img src="plots/quaternion_components_vs_time.svg" alt="Quaternion components vs time" width="600"/>
</p>
This plot shows the time evolution of the four quaternion components (qw, qx, qy, qz) as recorded from the sensor. It provides a direct view of the raw orientation data over time.

### Estimated Frequency and Phase vs Time
<p align="center">
  <img src="plots/estimated_frequency_vs_time.svg" alt="Estimated frequency vs time" width="600"/>
</p>
This figure displays the estimated oscillation frequency and phase of the signal over time, as computed by the frequency estimator. It helps visualize how the dominant frequency and phase evolve.

### Phase Clustering (p_GPR) Colored by Label
<p align="center">
  <img src="plots/phases_in_p_GPR_colored_by_label.svg" alt="Phases in p_GPR colored by label" width="400"/>
</p>
This polar plot shows the distribution of phase points, colored by their cluster label as determined by phase-based k-means. Cluster centers are marked, and invalid points (with NaN values) are highlighted.

### Quaternion Euler Angles: Raw vs GPR-Smoothed
<p align="center">
  <img src="plots/quaternion_euler_angles_raw_vs_gpr_smoothed.svg" alt="Quaternion Euler angles raw vs GPR-smoothed" width="600"/>
</p>
This plot compares the raw and GPR-smoothed Euler angles (roll, pitch, yaw) derived from the quaternion data. It demonstrates the effect of GPR smoothing on orientation estimation.

### Lag Estimates vs Time
<p align="center">
  <img src="plots/lag_estimates_vs_time.svg" alt="Lag estimates vs time" width="600"/>
</p>
This figure shows the estimated lag (phase delay) between the model and the observed signal over time, which can indicate synchronization or tracking performance.

<!-- ### Raw Lag Signal (qy Deviation) vs Time
<p align="center">
  <img src="plots/raw_lag_signal_vs_time.svg" alt="Raw lag signal vs time" width="600"/>
</p>
This plot presents the raw lag signal, specifically the deviation in the qy component, as a function of time. It provides insight into the instantaneous error or deviation in the signal.

- Each plot is also available as a PNG for compatibility. -->

## Main Components

### `phase_based_GPR_updated.py`
- Contains the `Phase_based_GPR` class for phase-based GPR modeling.
- Includes phase clustering, data buffering, and GPR estimation routines.

### `quatOscGPR.py`
- Loads and preprocesses quaternion and acceleration data.
- Estimates frequency and phase, applies GPR smoothing.
- Generates and saves all result plots.

## Data

- Place your time and quaternion/acceleration data in the `data/` folder.
- File names and formats should match those referenced in `quatOscGPR.py`.


