import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import mplfinance as mpf

from scipy.stats import norm
from scipy.special import gammaln, logsumexp

from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf

def preprocessing(df, n_init=1):
    """
    data cleaning and processing
    :param df: raw data from data_download.py
    :param n_init: number of initial samples, default=1
    :return: (df, init_price) init_price=samples for the first n_init rows
    """
    df = df.copy()

    print("=" * 10, "Preprocessing Begin", "=" * 10)
    ticker = df.iloc[0, :]
    print(f"\nTicker: {ticker[1]}")
    df.columns = ['date', 'close', 'high', 'low', 'open', 'volume']
    df = df.drop(index=[0, 1])
    print("Original Data Shape: ", df.shape)

    # convert data type
    for col in ['close', 'high', 'low', 'open']:
        df[col] = df[col].astype(float)
    df['volume'] = df['volume'].astype(int)

    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df.set_index('date', inplace=True)

    # calculate the daily, overnight, intraday return
    df = make_features(df)

    init_price = df.iloc[:n_init, :]
    df = df.iloc[n_init:, :]
    df = df.dropna()

    print("Data Shape After Preprocessing: ", df.shape)
    with pd.option_context('display.max_columns', None, ):
        print(df.head())
    print("=" * 10, "Preprocessing End", "=" * 10, "\n\n")

    return df, init_price


def make_features(df):
    """
    :param df: contains columns ohlc=['close', 'high', 'low', 'open']
    :return: df: contains columns ohlc, log_ohlc, ['r_daily', 'r_overnight', 'r_intraday', 'amplitude', 'CLV']
    """
    df['log_close'] = np.log(df['close'])
    df['log_open'] = np.log(df['open'])
    df['log_high'] = np.log(df['high'])
    df['log_low'] = np.log(df['low'])

    df['r_daily'] = df['log_close'].diff()
    df['r_overnight'] = df['log_open'] - df['log_close'].shift(1)
    df['r_intraday'] = df['log_close'] - df['log_open']
    df['r_u'] = df['log_high'] - df['log_open']
    df['r_d'] = df['log_low'] - df['log_open']

    # ohlc structure
    df['amplitude'] = (df['high'] - df['low']) / df['close'].shift(1)
    df['CLV'] = (2 * df['close'] - df['low'] - df['high']) / (df['high'] - df['low'])

    return df


# the functions to estimate VAR(p) parameters
def ols(y, X):
    X_ = np.c_[np.ones(len(X)), X]
    beta = np.linalg.lstsq(X_, y, rcond=None)[0]
    resid = y - np.dot(X_, beta)
    s2 = resid.var(ddof=X_.shape[1])
    return beta, resid, s2

def proj(X, Z):
    Z_ = np.c_[np.ones(len(Z)), Z]
    Pz = Z_.dot(np.linalg.pinv(Z_.T.dot(Z_))).dot(Z_.T)
    return Pz.dot(X)


# realization of Becker (2007)
# F^{-1}_{A|Z=z}(z, u)
def inv_FA_Z(z, u):
    return .5 * z - np.sqrt(.25 * z * z - .5 * np.log(u))

# F_(B|Z=z, A=a)(b)
def FB_ZA(b, z, a, tol=1e-12, kmax=2000):
    lower = max(0., z)
    if b <= lower:
        return 0.

    # first term
    pref = np.exp(2 * a * (a - z)) / (z - 2 * a)
    S = 0.

    def term(k):
        c1 = z - 2 * a + 2 * k * (b-a)
        c2 = z + 2 * k * (b-a)

        t1 = (k + 1) * c1 * np.exp(-.5 * (c1 * c1 - z * z))
        t2 = -k * c2 * np.exp(-.5 * (c2 * c2 - z * z))
        return t1 + t2
    S += term(0)
    for n in range(1, kmax+1):
        tp = term(n)
        tn = term(-n)
        S += tp + tn
        if max(abs(tp), abs(tn)) < tol:
            break
    return pref * S

# f_(B|Z=z, A=a)(b)
def fB_ZA(b, z, a, tol=1e-12, kmax=2000):
    pref = np.exp(2 * a * (a - z)) / (z - 2 * a)
    S = 0.
    def term(k):
        e1 = z + 2 * k * (b - a)
        c1 = 1 - e1 ** 2

        e2 = z - 2 * a + 2 * k * (b - a)
        c2 = 1 - e2 ** 2

        t1 = -2 * k * k * c1 * np.exp(-.5 * (e1 * e1 - z * z))
        t2 = 2 * k * (k+1) * c2 * np.exp(-.5 * (e2 * e2 - z * z))
        return t1 + t2
    for n in range(1, kmax+1):
        tp = term(n)
        tn = term(-n)
        S += tp + tn
        if max(abs(tp), abs(tn)) < tol:
            break
    return pref * S

# b_bar
def b_bar(z, a, u):
    zp = max(0., z)
    t1 = 0.5 * np.log(1/(zp - a))
    t2 = .5 * z
    t3 = np.sqrt(.25 * z * z - .5 * (1 + np.log(1 + a * a / (abs(z) + .01))) * np.log(1. - u))
    return t1 + t2 + t3

# realization of algorithm 2
def inv_FB_ZA(u, z, a, tol=1e-10, max_iter=1000):
    assert 0. < u < 1.

    l = max(0., z)
    r = np.inf
    xn = b_bar(z, a, u)

    for _ in range(max_iter):
        xo = xn
        f = fB_ZA(xo, z, a)
        F = FB_ZA(xo, z, a)

        if F < u:
            l = xo
        else:
            r = xo

        xn = xo - (F - u) / f

        if not (l < xn < r):
            xn = .5 * (l + r) if np.isfinite(r) else 1.2 * (l + .1)

        if abs(xn - xo) < tol:
            return .5 * (xn + xo)
    return xn


# function for analysis and visualization
def plot_price_path(model, params, n_row=2, n_col=2, scaling_bound=None, scaling=False, seed=None):
    if seed is not None:
        model.reset_state(seed)

    paths = []
    pmin, pmax = np.inf, -np.inf
    for _ in range(n_row * n_col):
        path = model.simulate(**params)
        pmin = min(pmin, path['low'].min())
        pmax = max(pmax, path['high'].max())
        paths.append(path)

    fig, axes = plt.subplots(n_row, n_col, figsize=(n_col * 4, n_row * 3), tight_layout=True)
    axes = axes.flatten()
    fig.suptitle(f'Sim Paths by {model.name} (lambda={model.signal_scale}, c={model.noise_scale})')

    for i in range(n_row * n_col):
        ax = axes[i]
        ax.grid()
        if scaling:
            ax.set_ylim(bottom=pmin-20, top=pmax+20)
        elif scaling_bound:
            ax.set_ylim(bottom=scaling_bound[0], top=scaling_bound[1])
        mpf.plot(paths[i], type='candle', ax=ax, style='yahoo')

    plt.show()


def plot_rt_dist(model, params, real_data, n_sims=10000):
    params['n_days'] = n_sims
    path = model.simulate(**params)
    path = make_features(path)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), tight_layout=True)
    axes[0].hist(path['r_daily'], bins=30, alpha=0.6, density=True, label='sim')
    axes[0].hist(real_data['r_daily'], bins=30, alpha=0.4, density=True, label='real')
    axes[0].set_title('Daily Return')
    axes[0].legend()

    axes[1].hist(path['r_overnight'], bins=30, alpha=0.6, density=True, label='sim')
    axes[1].hist(real_data['r_overnight'], bins=30, alpha=0.4, density=True, label='real')
    axes[1].set_title('Overnight Return')
    axes[1].legend()

    axes[2].hist(path['r_intraday'], bins=30, alpha=0.6, density=True, label='sim')
    axes[2].hist(real_data['r_intraday'], bins=30, alpha=0.4, density=True, label='real')
    axes[2].set_title('Intraday Return')
    axes[2].legend()

    plt.show()



def acf_plot(path, title, lags=10, single_pic=False):
    if not single_pic:
        fig, ax = plt.subplots(nrows=2, ncols=2)
        plt.suptitle(title)
        plot_acf(path['r_daily'].dropna(), lags=lags, ax=ax[0, 0], title='Daily Return')
        plot_acf(path['r_overnight'].dropna(), lags=lags, ax=ax[0, 1], title='Overnight Return')
        plot_acf(path['r_intraday'].dropna(), lags=lags, ax=ax[1, 0], title='Intraday Return')
        plt.delaxes(ax[1, 1])
        plt.tight_layout()
        plt.show()
    else:
        fig, ax = plt.subplots(nrows=1, ncols=1)
        plt.suptitle(title)
        plot_acf(path['r_daily'].dropna(), lags=lags, ax=ax,title='Daily Return')
        plt.show()



# simulate path
def simulate_paths(model, params, n_samples, plot_path=False):
    paths = []
    for i in range(n_samples):
        path = model.simulate(**params)
        if plot_path:
            mpf.plot(path, type='candle', style='yahoo')
            plt.show()
        path = path.reset_index().rename(columns={'index': 'date'})
        path['path_id'] = i
        paths.append(path)
    sim = pd.concat(paths, ignore_index=True)
    return sim

def flatten_var_garch_params(var_params, gN, gD, p):
    flat = {}

    flat["p"] = p
    flat["muN"] = var_params["muN"]
    flat["muD"] = var_params["muD"]
    flat["sigmaN"] = var_params["sigmaN"]
    flat["sigmaD"] = var_params["sigmaD"]
    flat["delta"] = var_params["delta"]

    piN = var_params["pi_listN"]
    piD = var_params["pi_listD"]

    for lag in range(p):
        flat[f"piN_lag{lag+1}_rN"] = float(piN[lag, 0])
        flat[f"piN_lag{lag+1}_rD"] = float(piN[lag, 1])
        flat[f"piD_lag{lag+1}_rN"] = float(piD[lag, 0])
        flat[f"piD_lag{lag+1}_rD"] = float(piD[lag, 1])

    # garch: keys ~ {'omega','aNN','aDN','bNN','bDN','h0','h'}
    for key, val in gN.items():
        if key == "h":
            continue
        flat[f"garchN_{key}"] = float(val)

    for key, val in gD.items():
        if key == "h":
            continue
        flat[f"garchD_{key}"] = float(val)

    return flat


def cal_theta_dist(model, params, n_sims=100000, window=30):
    params['n_days'] = n_sims
    path = model.simulate(**params, date=False)
    m = path['low'].rolling(window=window).min()
    M = path['high'].rolling(window=window).max()
    theta = M/m - 1
    plt.hist(theta, bins=50)
    # plt.title('Empirical Distribution of theta')
    plt.show()
    return theta




