# region imports
from AlgorithmImports import *
import numpy as np
import pandas as pd
# endregion

class AbanicoWalkForwardAtr(QCAlgorithm):

    def Initialize(self):
        self.SetStartDate(2016, 1, 1)
        self.SetEndDate(2026, 5, 20)
        self.SetCash(100000)

        # --- 1) Activo ---
        # Crypto subscription (ejemplo: Coinbase). Puedes cambiar market.
        self.symbol = self.AddCrypto("BTCUSD", Resolution.Daily, market=Market.COINBASE).Symbol  # [2](https://www.quantconnect.com/docs/v2/writing-algorithms/securities/asset-classes/crypto/requesting-data)

        # --- 2) Parámetros ---
        self.periods = [4, 14, 21, 30, 45, 60, 90, 120, 180]
        self.lookback = 250

        self.atr_window = 30
        self.atr_mult = 2.0

        # Grid walk-forward (como tu idea)
        self.entry_grid = list(range(40, 80, 5))
        self.exit_grid  = list(range(10, 50, 5))

        # Defaults (fallback)
        self.entry_pct = 55
        self.exit_pct  = 40

        # --- 3) Indicadores nativos ---
        self.emas = [self.EMA(self.symbol, p, Resolution.Daily) for p in self.periods]
        self.atr = self.ATR(self.symbol, self.atr_window, MovingAverageType.Simple, Resolution.Daily)  # [3](https://www.quantconnect.com/docs/v2/writing-algorithms/indicators/supported-indicators/average-true-range)

        # RollingWindow para el indicador abanico (para percentiles OOS)
        self.ind_window = RollingWindow[float](self.lookback)

        # Estado de trailing stop
        self.in_trade = False
        self.highest = 0.0
        self.stop_price = 0.0

        # Warmup: asegura EMAs + ATR + ventana percentil
        warm = max(max(self.periods), self.atr_window, self.lookback) + 5
        self.SetWarmUp(warm, Resolution.Daily)

        # --- 4) Programación del Walk-Forward anual ---
        # En crypto puedes programar eventos diarios/por fecha con Scheduled Events [4](https://www.quantconnect.com/docs/v2/writing-algorithms/scheduled-events)[5](https://github.com/QuantConnect/Documentation/blob/master/skill-templates/scheduled-events/SKILL.md)
        self.last_optimized_year = None

        self.Debug("Initialized.")

    # --------------------------
    # Helpers: indicador y percentiles
    # --------------------------
    def _fan_indicator(self, price):
        # Abanico_Brechas_EWN = sum(EMA_i - EMA_{i+1}) / Close
        ema_vals = [e.Current.Value for e in self.emas]
        gaps = 0.0
        for i in range(len(ema_vals) - 1):
            gaps += (ema_vals[i] - ema_vals[i+1])
        return gaps / float(price) if price != 0 else 0.0

    def _percentile(self, values, pct):
        # values: lista/np array
        return float(np.percentile(values, pct))

    # --------------------------
    # Walk-forward anual (entrena con año previo)
    # --------------------------
    def _optimize_for_year(self, year):
        # Entrenamiento: año anterior completo
        train_start = datetime(year - 1, 1, 1)
        train_end   = datetime(year, 1, 1)

        hist = self.History(self.symbol, train_start, train_end, Resolution.Daily)
        if hist.empty:
            self.Debug(f"No history for training year {year-1}. Keeping defaults.")
            return

        # History puede venir con MultiIndex. Normalizamos a DataFrame simple:
        if isinstance(hist.index, pd.MultiIndex):
            hist = hist.reset_index(level=0, drop=True)

        # Construimos series OHLC
        o = hist["open"].astype(float)
        h = hist["high"].astype(float)
        l = hist["low"].astype(float)
        c = hist["close"].astype(float)

        # Indicador abanico via pandas ewm (equivalente a tu ewm(span=p, adjust=False))
        ewm = {}
        for p in self.periods:
            ewm[p] = c.ewm(span=p, adjust=False).mean()

        ind = 0.0
        for i in range(len(self.periods) - 1):
            ind += (ewm[self.periods[i]] - ewm[self.periods[i+1]])
        ind = ind / c

        # ATR (promedio simple del True Range) para simular trailing stop como tú
        prev_close = c.shift(1)
        tr = pd.concat([
            (h - l),
            (h - prev_close).abs(),
            (l - prev_close).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_window, min_periods=1).mean()

        # Precomputamos percentiles rolling (umbral depende de ventana)
        # Para no usar el dato del mismo día en el umbral, desplazamos 1
        rolling = ind.rolling(self.lookback, min_periods=self.lookback)

        best_sharpe = -1e9
        best_params = None

        for ep in self.entry_grid:
            for xp in self.exit_grid:
                if ep <= xp:
                    continue

                entry_th = rolling.quantile(ep/100.0).shift(1)
                exit_th  = rolling.quantile(xp/100.0).shift(1)

                # Señales (decisión basada en ind vs umbral calculado hasta t-1)
                entry_sig = (ind > entry_th).shift(1).fillna(False)
                exit_sig  = (ind < exit_th).shift(1).fillna(False)

                # Retorno “mercado” open-to-open (como tu idea)
                mkt_ret = o.pct_change().fillna(0.0)

                in_trade = False
                highest = 0.0
                stop = 0.0
                pos = np.zeros(len(ind), dtype=float)

                for i in range(len(ind)):
                    if in_trade:
                        # Trailing stop
                        if h.iloc[i] > highest:
                            highest = h.iloc[i]
                            new_stop = highest - (atr.iloc[i] * self.atr_mult)
                            if new_stop > stop:
                                stop = new_stop

                        if l.iloc[i] <= stop:
                            in_trade = False
                        elif bool(exit_sig.iloc[i]):
                            in_trade = False

                    if (not in_trade) and bool(entry_sig.iloc[i]):
                        in_trade = True
                        highest = o.iloc[i]
                        stop = highest - (atr.iloc[i] * self.atr_mult)

                    pos[i] = 1.0 if in_trade else 0.0

                # Strategy returns
                strat_ret = np.roll(pos, 1) * mkt_ret.values
                strat_ret[0] = 0.0

                # Métrica Sharpe (aprox anualizado)
                r = pd.Series(strat_ret, index=ind.index).dropna()
                if len(r) < 50:
                    continue
                vol = r.std(ddof=0) * np.sqrt(252)
                if vol <= 0:
                    continue
                ann = (1.0 + r).prod() ** (252 / max(len(r), 1)) - 1.0
                sharpe = ann / vol

                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = (ep, xp)

        if best_params is None:
            best_params = (55, 40)

        self.entry_pct, self.exit_pct = best_params
        self.Debug(f"[WFA] Year {year}: trained on {year-1}, best entry={self.entry_pct}, exit={self.exit_pct}, sharpe={best_sharpe:.2f}")

    # --------------------------
    # OnData: Trading OOS con los params vigentes
    # --------------------------
    def OnData(self, data: Slice):
        if self.IsWarmingUp:
            return

        bar = data.Bars.get(self.symbol)
        if bar is None:
            return

        # 1) Walk-forward trigger: al primer bar de cada año, optimiza con año previo
        y = self.Time.year
        if self.last_optimized_year != y:
            self._optimize_for_year(y)
            self.last_optimized_year = y

        # 2) Indicador abanico (con EMAs nativas ya actualizadas por LEAN)
        price = bar.Close
        ind_today = self._fan_indicator(price)

        # 3) Construcción de umbrales con historial (sin mirar el día actual en el umbral)
        # Necesitamos ventana llena; el umbral se calcula con valores previos.
        if self.ind_window.Count >= self.lookback:
            past = np.array([self.ind_window[i] for i in range(self.ind_window.Count)], dtype=float)
            entry_th = self._percentile(past, self.entry_pct)
            exit_th  = self._percentile(past, self.exit_pct)
        else:
            # Aún no hay suficiente historial del indicador
            self.ind_window.Add(ind_today)
            return

        invested = self.Portfolio[self.symbol].Invested

        # 4) Gestión trailing ATR (similar a tu loop)
        if invested:
            # Actualiza highest y stop
            if (not self.in_trade):
                self.in_trade = True
                self.highest = float(bar.High)
                self.stop_price = self.highest - (float(self.atr.Current.Value) * self.atr_mult)
            else:
                if float(bar.High) > self.highest:
                    self.highest = float(bar.High)
                    new_stop = self.highest - (float(self.atr.Current.Value) * self.atr_mult)
                    if new_stop > self.stop_price:
                        self.stop_price = new_stop

            # Salidas: stop intrabar o señal por umbral
            if float(bar.Low) <= self.stop_price:
                self.Liquidate(self.symbol, "ATR stop hit")
                self.in_trade = False
            elif ind_today < exit_th:
                self.Liquidate(self.symbol, "Exit threshold")
                self.in_trade = False

        else:
            self.in_trade = False
            # Entrada por umbral
            if ind_today > entry_th:
                self.SetHoldings(self.symbol, 1.0, tag=f"Entry pct={self.entry_pct}")

        # 5) Al final, guardamos el indicador de HOY para decisiones futuras (evita look-ahead)
        self.ind_window.Add(ind_today)