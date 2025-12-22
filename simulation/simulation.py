import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.stats import t as student_t


from utils import *

class GBM:
    """
    The basic model GBM, where sampling r_overnight and r_intraday via two independent discrete GBM, i.e. r_t^i = mu^i + sigma^i * Z_t^i, where i=N, D, Z_t are iid Gaussian distributions.
    Note that for simplicity, all instances with N or D represent the relation to overnight or intraday period, respectively.

    Attributes：
    seed: the seed for the random number generator, default=42
    """

    def __init__(self, seed=42):
        self.name = 'GBM'
        self.muN = 0
        self.muD = 0
        self.sigmaN = 0
        self.sigmaD = 0
        self.seed = seed
        self.rng = np.random.RandomState(self.seed)

    def fit(self, df):
        self.muN = df['r_overnight'].mean()
        self.muD = df['r_intraday'].mean()

        self.sigmaN = df['r_overnight'].std(ddof=1)
        self.sigmaD = df['r_intraday'].std(ddof=1)

        return self

    def simulate_one_step(self, C_prev):
        # open
        rN = self.rng.normal(loc=self.muN, scale=self.sigmaN)
        O = C_prev * np.exp(rN)

        # close
        rD = self.rng.normal(loc=self.muD, scale=self.sigmaD)
        C = O * np.exp(rD)

        # high and low
        z = rD/ self.sigmaD
        u1, u2 = self.rng.uniform(size=2)
        a = inv_FA_Z(z, u1)
        b = inv_FB_ZA(u2, z, a)
        L = O * np.exp(a * self.sigmaD)
        H = O * np.exp(b * self.sigmaD)

        return O, H, L, C

    def simulate(self, n_days, init_price):
        """
        Simulate one path.

        :param n_days: the number of days to simulate
        :param init_price: the initial price contains OHLC
        :return: a OHLC path with a length of 1+n_days
        """
        C_prev = init_price['close'].iloc[-1]
        start_date = init_price.index[-1]
        init_price = init_price[['open', 'high', 'low', 'close']].iloc[-1].to_list()
        rows = [init_price]

        for _ in range(n_days):
            O, H, L, C = self.simulate_one_step(C_prev)
            rows.append((O, H, L, C))
            C_prev = C

        index = pd.bdate_range(start_date, periods=1+n_days, freq='D')

        return pd.DataFrame(rows, columns=['open', 'high', 'low', 'close'], index=index)

    def reset_state(self, seed=42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def get_params(self):
        return {'muN': self.muN, 'sigmaN': self.sigmaN, 'muD': self.muD, 'sigmaD': self.sigmaD}


class VAR:
    """
    The basic recursive VAR(p) model, where p denotes a p-th autocorrelation
    :param p: the order of VAR, a positive integer, default=1
    """
    def __init__(self, p=1, seed=0):
        self.p = p

        self.name = f'VAR({p})'

        self.muN = 0 # the mean of overnight AR
        self.muD = 0 # the mean of intraday AR
        self.pi_listN = None # the matrix Pi for the autocorrelation term
        self.pi_listD = None
        self.delta = 0
        self.sigmaN = 0
        self.sigmaD = 0
        self.seed = seed
        self.rng = np.random.RandomState(self.seed)

        self.noise_scale = 1.0  # control SNR
        self.signal_scale = 1.0

    def fit(self, df):
        eN, eD = self._fit_var(df)
        return self

    def _fit_var(self, df):
        # data transformation
        rN, rD = df['r_overnight'].values, df['r_intraday'].values
        T = len(rN)
        p = self.p
        assert T > p, "Not enough observations"

        yN, yD = rN[p:], rD[p:]
        X = np.zeros((T - p, 2 * p))
        for i in range(1, p+1):
            X[:, 2*(i-1)] = rN[p-i:T-i]
            X[:, 2*(i-1) + 1] = rD[p-i:T-i]

        XN = X
        XD = np.c_[X, yN]

        # estimate the overnight parameters
        betaN, eN, s2N = ols(yN, XN)
        self.muN = betaN[0]
        self.pi_listN = betaN[1:].reshape(p, 2)
        self.sigmaN = np.sqrt(s2N)

        # estimate the intraday parameters
        XD = np.c_[XD[:, :-1], proj(XD[:, -1], XN)]
        betaD, eD, s2D = ols(yD, XD)
        self.muD = betaD[0]
        self.pi_listD = betaD[1:-1].reshape(p, 2)
        self.delta = betaD[-1]
        self.sigmaD = np.sqrt(s2D)

        return eN, eD

    def simulate_one_step(self, C_prev, rN_prev, rD_prev):
        # calculate the mean
        mN = self.muN
        mD = self.muD

        for i in range(1, self.p+1):
            mN += (self.pi_listN[i-1, 0] * rN_prev[-i] + self.pi_listN[i-1, 1] * rD_prev[-i]) * self.signal_scale
            mD += (self.pi_listD[i-1, 0] * rN_prev[-i] + self.pi_listD[i-1, 1] * rD_prev[-i]) * self.signal_scale

        # overnight
        rN = self.rng.normal(loc=mN, scale=self.sigmaN * self.noise_scale)
        O = C_prev * np.exp(rN)

        # intraday
        mD += self.delta * rN
        rD = self.rng.normal(loc=mD, scale=self.sigmaD * self.noise_scale)
        C = O * np.exp(rD)

        # high and low
        z = rD / (self.sigmaD * self.noise_scale)
        u1, u2 = self.rng.uniform(size=2)
        a = inv_FA_Z(z, u1)
        b = inv_FB_ZA(u2, z, a)
        L = O * np.exp(a * self.sigmaD * self.noise_scale)
        H = O * np.exp(b * self.sigmaD * self.noise_scale)

        return O, H, L, C, rN, rD

    def simulate(self, n_days, init_price, date=True):
        p = self.p

        assert len(init_price) > p, "not enough observations for initialization"
        C_prev = init_price['close'].iloc[-1]
        rN_prev, rD_prev = init_price['r_overnight'].iloc[-p:].to_numpy(), init_price['r_intraday'].iloc[-p:].to_numpy()
        start_date = init_price.index[-1]
        rows = init_price[['open', 'high', 'low', 'close']].iloc[-1].to_list()
        rows = [rows]

        for _ in range(n_days):
            O, H, L, C, rN, rD = self.simulate_one_step(C_prev, rN_prev, rD_prev)
            rows.append((O, H, L, C))
            C_prev = C
            rN_prev[:p-1], rD_prev[:p-1] = rN_prev[1:], rD_prev[1:]
            rN_prev[p-1], rD_prev[p-1] = rN, rD

        index = pd.bdate_range(start_date, periods=1 + n_days, freq='B') if date else None

        return pd.DataFrame(rows, columns=['open', 'high', 'low', 'close'], index=index)


    def reset_state(self, seed=42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def get_params(self):
        return {'muN': self.muN, 'pi_listN': self.pi_listN, 'sigmaN': self.sigmaN,
                'muD': self.muD, 'pi_listD': self.pi_listD, 'sigmaD': self.sigmaD,
                'delta': self.delta}


class VAR_GARCH(VAR):
    MIN_VAR = 1e-12

    def __init__(self, p=1, seed=0):
        super().__init__(p, seed)
        self.name = 'VAR-GARCH'

        self.garchN = None
        self.garchD = None

    def fit(self, df):
        eN, eD = self._fit_var(df)
        gpN, gpD = self._fit_coupled_garch(eN, eD)
        self.garchN = gpN
        self.garchD = gpD
        return self

    def simulate_one_step(self, C_prev, rN_prev, rD_prev,
                          epsN_prev, epsD_prev, hN_prev, hD_prev):
        mN, mD = self.muN, self.muD
        gpN, gpD = self.garchN, self.garchD

        for i in range(1, self.p+1):
            mN += (self.pi_listN[i-1, 0] * rN_prev[-i] + self.pi_listN[i-1, 1] * rD_prev[-i]) * self.signal_scale
            mD += (self.pi_listD[i-1, 0] * rN_prev[-i] + self.pi_listD[i-1, 1] * rD_prev[-i]) * self.signal_scale

        # overnight
        hN_t = (gpN['omega'] +
                gpN['aNN'] * (epsN_prev ** 2) +
                gpN['aDN'] * (epsD_prev ** 2) +
                gpN['bNN'] * hN_prev +
                gpN['bDN'] * hD_prev)
        hN_t = max(hN_t, self.MIN_VAR)

        epsN = np.sqrt(hN_t) * self.rng.normal()
        rN = mN + epsN * self.noise_scale
        O = C_prev * np.exp(rN)

        # intraday
        hD_t = (gpD['omega'] +
                gpD['gamma'] * (epsN ** 2) +
                gpD['aDD'] * (epsD_prev ** 2) +
                gpD['aND'] * (epsN_prev ** 2) +
                gpD['bDD'] * hD_prev +
                gpD['phi'] * hN_t)
        hD_t = max(hD_t, self.MIN_VAR)

        mD += self.delta * rN
        epsD = np.sqrt(hD_t) * self.rng.normal()
        rD = mD + epsD * self.noise_scale
        C = O * np.exp(rD)

        # high and low
        z = rD / (np.sqrt(hD_t) * self.noise_scale)
        u1, u2 = self.rng.uniform(size=2)
        a = inv_FA_Z(z, u1)
        b = inv_FB_ZA(u2, z, a)
        L = O * np.exp(a * np.sqrt(hD_t) * self.noise_scale)
        H = O * np.exp(b * np.sqrt(hD_t) * self.noise_scale)


        return O, H, L, C, rN, rD, epsN, epsD, hN_t, hD_t

    def simulate(self, n_days, init_price, info_path=False):
        p = self.p
        assert len(init_price) > p, "not enough observations for initialization"
        C_prev = init_price['close'].iloc[-1]
        rN_prev, rD_prev = init_price['r_overnight'].iloc[-p:].to_numpy(), init_price['r_intraday'].iloc[-p:].to_numpy()
        start_date = init_price.index[-1]
        rows = init_price[['open', 'high', 'low', 'close']].iloc[-1].to_list()
        rows = [rows]

        hN_prev = self.garchN['h0'] if np.isfinite(self.garchN['h0']) else np.var(rN_prev)
        hD_prev = self.garchD['h0'] if np.isfinite(self.garchD['h0']) else np.var(rD_prev)
        hN_prev = max(hN_prev, self.MIN_VAR)
        hD_prev = max(hD_prev, self.MIN_VAR)
        epsN_prev = 0.0
        epsD_prev = 0.0

        rN_path = [rN_prev[-1]]
        rD_path = [rD_prev[-1]]
        stdN_path = [np.sqrt(hN_prev)]
        stdD_path = [np.sqrt(hD_prev)]

        for _ in range(n_days):
            O, H, L, C, rN, rD, epsN, epsD, hN, hD = self.simulate_one_step(C_prev, rN_prev, rD_prev, epsN_prev, epsD_prev, hN_prev, hD_prev)
            rows.append((O, H, L, C))
            rN_path.append(rN)
            rD_path.append(rD)
            stdN_path.append(np.sqrt(hN))
            stdD_path.append(np.sqrt(hD))
            C_prev = C
            rN_prev[:p-1], rD_prev[:p-1] = rN_prev[1:], rD_prev[1:]
            rN_prev[p-1], rD_prev[p-1] = rN, rD
            epsN_prev, epsD_prev = epsN, epsD
            hN_prev, hD_prev = hN, hD

        index = pd.bdate_range(start_date, periods=1 + n_days, freq='B')

        sim_path = pd.DataFrame(rows, columns=['open', 'high', 'low', 'close'], index=index)

        if info_path:
            return sim_path, rN_path, rD_path, stdN_path, stdD_path
        return sim_path

    def get_params(self):
        garchN = self.garchN.copy()
        garchD = self.garchD.copy()
        del garchN['h'], garchD['h']
        return {'muN': self.muN, 'pi_listN': self.pi_listN, 'sigmaN': self.sigmaN,
                'muD': self.muD, 'pi_listD': self.pi_listD, 'sigmaD': self.sigmaD,
                'delta': self.delta}, garchN, garchD

    def _map_params(self, theta):
        """
        theta (12-dim):
          [0] log ωN
          [1:4]  u_αNN, u_αDN, u_βNN, u_βDN
          [5] log ωD
          [6:10] u_αDD, u_αND, u_βDD, u_γ, u_φ
          [11] log hN0_init
        """
        a0N, u_aNN, u_aDN, u_bNN, u_bDN, a0D, u_aDD, u_aND, u_bDD, u_g, u_phi, a_hN0 = theta

        omegaN = np.exp(a0N)
        omegaD = np.exp(a0D)

        A1 = np.exp(u_aNN)
        A2 = np.exp(u_aDN)
        B1 = np.exp(u_bNN)
        B2 = np.exp(u_bDN)
        sN = A1 + A2 + B1 + B2
        if sN <= 0:
            aNN = aDN = bNN = bDN = 0.0
        else:
            scaleN = 0.995 / (1 + sN)
            aNN = A1 * scaleN
            aDN = A2 * scaleN
            bNN = B1 * scaleN
            bDN = B2 * scaleN

        A3 = np.exp(u_aDD)
        A4 = np.exp(u_aND)
        B3 = np.exp(u_bDD)
        G = np.exp(u_g)
        P = np.exp(u_phi)
        sD = A3 + A4 + B3 + G + P
        if sD <= 0:
            aDD = aND = bDD = gamma = phi = 0.0
        else:
            scaleD = 0.995 / (1 + sD)
            aDD = A3 * scaleD
            aND = A4 * scaleD
            bDD = B3 * scaleD
            gamma = G * scaleD
            phi = P * scaleD

        hN0 = np.exp(a_hN0)  # 初始 hN
        pars = dict(omegaN=omegaN, aNN=aNN, aDN=aDN, bNN=bNN, bDN=bDN,
                    omegaD=omegaD, aDD=aDD, aND=aND, bDD=bDD, gamma=gamma, phi=phi,
                    hN0=hN0)
        return pars

    def _build_h_paths(self, eN, eD, pars):
        T = len(eN)
        hN = np.empty(T, dtype=float)
        hD = np.empty(T, dtype=float)
        hN[0] = max(pars['hN0'], 1e-8)
        hD[0] = max(np.var(eD, ddof=1), 1e-8)

        for t in range(1, T):
            hN[t] = (pars['omegaN'] +
                     pars['aNN'] * (eN[t - 1] ** 2) +
                     pars['aDN'] * (eD[t - 1] ** 2) +
                     pars['bNN'] * hN[t - 1] +
                     pars['bDN'] * hD[t - 1])
            if hN[t] <= 0:
                hN[t] = self.MIN_VAR

            hD[t] = (pars['omegaD'] +
                     pars['gamma'] * (eN[t] ** 2) +
                     pars['aDD'] * (eD[t - 1] ** 2) +
                     pars['aND'] * (eN[t - 1] ** 2) +
                     pars['bDD'] * hD[t - 1] +
                     pars['phi'] * hN[t])
            if hD[t] <= 0:
                hD[t] = self.MIN_VAR

        return hN, hD

    def _negloglik_coupled(self, theta, eN, eD):
        pars = self._map_params(theta)
        hN, hD = self._build_h_paths(eN, eD, pars)
        nll = 0.5 * np.sum(np.log(hN) + (eN ** 2) / hN) + 0.5 * np.sum(np.log(hD) + (eD ** 2) / hD)
        reg = 1e-8 * (pars['omegaN'] ** 2 + pars['omegaD'] ** 2 +
                      pars['aNN'] ** 2 + pars['aDN'] ** 2 + pars['bNN'] ** 2 + pars['bDN'] ** 2 +
                      pars['aDD'] ** 2 + pars['aND'] ** 2 + pars['bDD'] ** 2 + pars['gamma'] ** 2 + pars['phi'] ** 2)
        return nll + reg

    def _fit_coupled_garch(self, eN, eD, maxiter=2000):

        varN = np.var(eN, ddof=1) if len(eN) > 1 else eN[0] ** 2
        varD = np.var(eD, ddof=1) if len(eD) > 1 else eD[0] ** 2
        x0 = np.array([
            np.log(max(varN * 0.05, 1e-8)),  # log ωN
            np.log(0.05), np.log(0.02), np.log(0.85), np.log(0.02),  # u_αNN, u_αDN, u_βNN, u_βDN
            np.log(max(varD * 0.05, 1e-8)),  # log ωD
            np.log(0.10), np.log(0.02), np.log(0.85), np.log(0.02), np.log(0.05),  # u_αDD,u_αND,u_βDD,u_γ,u_φ
            np.log(max(varN, 1e-6))  # log hN0_init
        ], dtype=float)

        res = minimize(self._negloglik_coupled, x0, args=(eN, eD), method="L-BFGS-B",
                       options={"maxiter": maxiter})
        if not res.success:
            print("[WARN] Coupled-GARCH optimization:", res.message)

        pars = self._map_params(res.x)
        hN, hD = self._build_h_paths(eN, eD, pars)

        M = np.array([[pars['aNN'] + pars['bNN'], pars['aDN'] + pars['bDN']],
                      [pars['gamma'] + pars['aND'] + pars['phi'], pars['aDD'] + pars['bDD']]], dtype=float)
        I = np.eye(2)
        try:
            h_bar = np.linalg.solve(I - M, np.array([pars['omegaN'], pars['omegaD']]))
        except np.linalg.LinAlgError:
            h_bar = np.array([np.nan, np.nan])

        # gpN = dict(omega=pars['omegaN'], aNN=pars['aNN'], aDN=pars['aDN'],
        #            bNN=pars['bNN'], bDN=pars['bDN'], h0=float(hN[0]), h=hN)
        # gpD = dict(omega=pars['omegaD'], aDD=pars['aDD'], aND=pars['aND'],
        #            bDD=pars['bDD'], gamma=pars['gamma'], phi=pars['phi'],
        #            h0=float(hD[0]), h=hD)
        gpN = dict(omega=pars['omegaN'], aNN=pars['aNN'], aDN=pars['aDN'],
                   bNN=pars['bNN'], bDN=pars['bDN'], h0=float(h_bar[0]), h=hN)
        gpD = dict(omega=pars['omegaD'], aDD=pars['aDD'], aND=pars['aND'],
                   bDD=pars['bDD'], gamma=pars['gamma'], phi=pars['phi'],
                   h0=float(h_bar[1]), h=hD)
        return gpN, gpD


def rolling_estimate_var_garch(df, p, window, step, output, seed=0):
    results = []
    max_date = df.index.max()

    first = df.index.min().normalize()
    start_date = pd.Timestamp(first.year, first.month, 1)

    while True:
        end_date = start_date + pd.DateOffset(years=window)

        if end_date > max_date:
            break

        window_df = df[(df.index >= start_date) & (df.index < end_date)]

        if len(window_df) < p + 5:
            continue

        model = VAR_GARCH(p, seed=seed)
        model.fit(window_df)

        var, gN, gD = model.get_params()
        row = flatten_var_garch_params(var, gN, gD, p)

        win_start = window_df.index[0]
        win_end = window_df.index[-1]

        row["param_name"] = f"{win_start.strftime('%Y%m%d')}_{win_end.strftime('%Y%m%d')}"
        row["p"] = p
        row["model"] = "VAR_GARCH"
        row["aux"] = f"window={window}, step={step}"

        results.append(row)
        start_date += pd.DateOffset(months=step)

    params_df = pd.DataFrame(results)
    params_df.to_csv(output, index=False)

    return params_df


