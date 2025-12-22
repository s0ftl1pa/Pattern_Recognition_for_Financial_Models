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

    model = VAR(1, 0)
    model = model.fit(data)
    print(model.pi_listN)
    print(model.pi_listD)
    print(model.get_params())

    # signal_scales = [0.001, 0.01, 0.03, 0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
    signal_scales = [1.]

    for signal_scale in signal_scales:
        print("noise scale=", signal_scale)
        model.signal_scale = signal_scale
        model.reset_state()

        params = {
            'n_days': 2500,
            'init_price': init_price,
        }

        theta = cal_theta_dist(model, params)
        # qs = [0.5, 0.9, 0.95, 0.99, 0.995, 0.999]
        qs = np.array(list(range(100))) * 0.01
        theta_q = theta.quantile(qs)

        theta_max = theta.max()
        for i in theta_q:
            print(i)
        print(theta_max)
        print(theta_q.mean())

        # plot_price_path(model, params, n_row=2, n_col=1, scaling_bound=(1950, 2150))
        # plot_rt_dist(model, params, data)
        # p = params.copy()
        # p['n_days'] = 10000
        # path = model.simulate(**params)
        # path = make_features(path)
        # acf_plot(path, f"{model.name} with noise scale={model.noise_scale}", single_pic=True)

        # train_sim = simulate_paths(model, params, n_samples=50)
        # train_sim.to_parquet(f'./data/sim_train_{model.name}_{START_YEAR}_{END_YEAR}_signal={model.signal_scale}_noise={model.noise_scale}.parquet')
        # del train_sim
        # valid_sim = simulate_paths(model, params, n_samples=10, plot_path=True)
        # valid_sim.to_parquet(f'./data/sim_valid_{model.name}_{START_YEAR}_{END_YEAR}_signal={model.signal_scale}_noise={model.noise_scale}.parquet')
        # del valid_sim
        # test_sim = simulate_paths(model, params, n_samples=20)
        # test_sim.to_parquet(f'./data/sim_test_{model.name}_{START_YEAR}_{END_YEAR}_signal={model.signal_scale}_noise={model.noise_scale}.parquet')
        # del test_sim

    # params_df = rolling_estimate_var_garch(data, 1, 5, 1, './data/var_garch_params.csv')


if __name__ == '__main__':
    main()
