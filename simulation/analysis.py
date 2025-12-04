import matplotlib.pyplot as plt

from utils import *
from simulation import *

def main():
    SEED = 42

    START_YEAR = 2015
    END_YEAR = 2024
    data = pd.read_csv('./data/^GSPC_1995-01-01-2025-01-01.csv')
    data, init_price = preprocessing(data, n_init=2)
    data = data[(data['year'] <= END_YEAR) & (data['year'] >= START_YEAR)]
    idx = data.index
    init_ind = idx[[0, 1]]
    init_price = data.loc[init_ind]
    data = data.drop(index=init_ind)

    print(data.head())
    print(init_price.head())

    model = VAR_GARCH(1, 0)
    model = model.fit(data)

    noise_scales = [0.5, 0.7, 1.0, 1.3, 1.5]

    for noise_scale in noise_scales:
        print("noise scale=", noise_scale)
        model.noise_scale = noise_scale

        params = {
            'n_days': 2500,
            'init_price': init_price,
        }
        plot_price_path(model, params)

        train_sim = simulate_paths(model, params, n_samples=50)
        train_sim.to_parquet(f'./data/sim_train_{model.name}_{START_YEAR}_{END_YEAR}_noise={noise_scale}.parquet')
        del train_sim
        valid_sim = simulate_paths(model, params, n_samples=10)
        valid_sim.to_parquet(f'./data/sim_valid_{model.name}_{START_YEAR}_{END_YEAR}_noise={noise_scale}.parquet')
        del valid_sim
        test_sim = simulate_paths(model, params, n_samples=20)
        test_sim.to_parquet(f'./data/sim_test_{model.name}_{START_YEAR}_{END_YEAR}_noise={noise_scale}.parquet')
        del test_sim

    # params_df = rolling_estimate_var_garch(data, 1, 5, 1, './data/var_garch_params.csv')


if __name__ == '__main__':
    main()
