# Chapter 4: Neural Surrogate Architecture (U-Net vs. Fourier Neural Operator)

## 4.1 Problem Formulation & Input Representation
The surrogate model learns an autoregressive mapping from static basin topography and dynamic hydrologic forcing to the next-step 2D surface water depth grid:

$$h_{t+1} = \mathcal{M}_\theta(z, n, I, R_t, h_t)$$

Input Tensor Shape: $(B, 5, 150, 150)$ containing:
1. Normalized bed elevation ($z$)
2. Manning's roughness coefficient ($n$)
3. Soil infiltration rate ($I$)
4. Instantaneous precipitation rate ($R_t$)
5. Prior water depth ($h_t$)

Output Tensor Shape: $(B, 1, 150, 150)$ representing water depth $h_{t+1}$ in meters. Non-negativity is enforced via a trailing `ReLU` activation head.

## 4.2 Architectures Implemented & Compared

### 1. Physics-Informed Flood U-Net (1.95M Parameters)
- 4 encoder downsampling stages with residual convolutional blocks and Group Normalization.
- 4 decoder upsampling stages with skip connections to preserve localized channel flow geometries.
- Multi-scale receptive field capturing both basin-wide catchment runoff and street-level curb ponding.

### 2. 2D Fourier Neural Operator (FNO-2D, 2.11M Parameters)
- Spectral convolutions in Fourier space: parameterizes the integral kernel directly in the frequency domain.
- 4 spectral convolution blocks with 16 truncated Fourier modes (`modes1=16, modes2=16`) and width 32.
- Invariance to grid discretization and non-local wave propagation modeling.

## 4.3 Training & Physics-Informed Mass Conservation Loss
Models were trained with an AdamW optimizer, cosine annealing learning rate scheduler, and a hybrid loss function:

$$\mathcal{L} = \mathcal{L}_{\text{MSE}}(h_{\text{pred}}, h_{\text{true}}) + \lambda_{\text{mass}} \mathcal{L}_{\text{mass}}$$

$$\mathcal{L}_{\text{mass}} = \left| \sum_{i,j} (h_{t+1} - h_t)_{i,j} \Delta A - (R_t - I_t) \Delta A \right|$$

Dataset split: 24 training scenarios (675 time steps), 6 validation scenarios (199 time steps) strictly partitioned by scenario ID to prevent temporal leakage.

## 4.4 Comparative Benchmark Results
Across 874 test steps:
- **U-Net:** **0.126 m RMSE**, **0.050 m MAE**, **0.486 NSE**, **1.45 ms** inference latency.
- **FNO-2D:** **0.182 m RMSE**, **0.044 m MAE**, **2.10 ms** inference latency.
- U-Net excelled at high-frequency spatial gradients along embankments and channels, whereas FNO excelled at broad pooling depressions.
