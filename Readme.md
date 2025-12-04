## Pattern Recognition for Financial Models

### Simulation
The part to implement financial model estimation and simulation.<br>
#### `data_download.py`
- Download historical OHLCV data from Yahoo Finance.
- Default. S&P500 `^GSPC` from `1995-01-01` to `2025-01-01`.

#### `utils.py`
- Various methods for preprocessing, feature engineering,sampling and plotting.

#### `simulation.py`
- Integrated financial models for simulation. We have realized GBM, VAR, VAR-GARCH model.
- Each model has unified `fit(...)`, `simulate_one_step(...)`, `simulation(...)` for estimation and simulation.
- Change attribute `noise_scale` to control SNR of returns.

#### `analysis.py`
- Entry point for simulation. It can implement more statistical analysis from `utils.py`.
- We first now fit the model by the data from 2015-01-01 to 2025-01-01.