#=====================================================================================
# Mean Reversion Strategy Using True Strength Index (TSI) — v4
# =====================================================================================
# Expanded 20-symbol universe with proper portfolio management.
#
# Audit fixes applied:
#   [F1] Min hold period (2 bars) before indicator exits — prevents same-bar whipsaw
#   [F2] Max 5 concurrent positions — caps total exposure at ~100%
#   [F3] Per-position allocation = 20% (scaled for 5 slots)
#   [F4] Signal ranking — when multiple symbols trigger, pick most oversold
#   [F5] Backtest capped at 5 years (2019-2023)
#   [F6] Charting limited to portfolio + 1 representative TSI
# =====================================================================================

from AlgorithmImports import *


# ─────────────────────────────────────────────────────────────────────────────
class PureEMA:
    def __init__(self, period):
        self.period = period
        self.k = 2.0 / (period + 1.0)
        self.value = 0.0
        self.is_ready = False
        self._n = 0
        self._buf = 0.0

    def update(self, x):
        self._n += 1
        if self._n <= self.period:
            self._buf += x
            if self._n == self.period:
                self.value = self._buf / self.period
                self.is_ready = True
        else:
            self.value += self.k * (x - self.value)


# ─────────────────────────────────────────────────────────────────────────────
class TSI:
    def __init__(self, long_p=25, short_p=13, sig_p=7):
        self._ml = PureEMA(long_p)
        self._ms = PureEMA(short_p)
        self._al = PureEMA(long_p)
        self._as_ = PureEMA(short_p)   # renamed to avoid shadowing builtin
        self._sig = PureEMA(sig_p)
        self._prev_close = None
        self.value = 0.0
        self.signal = 0.0
        self.prev_value = 0.0
        self.prev_signal = 0.0
        self.is_ready = False
        self._n = 0
        self._warmup = long_p + short_p + sig_p

    def update(self, close):
        if self._prev_close is not None:
            m = close - self._prev_close
            self._ml.update(m)
            self._al.update(abs(m))
            if self._ml.is_ready:
                self._ms.update(self._ml.value)
                self._as_.update(self._al.value)
            if self._ms.is_ready and self._as_.is_ready:
                self.prev_value = self.value
                self.prev_signal = self.signal
                d = self._as_.value
                self.value = 100.0 * self._ms.value / d if d != 0 else 0.0
                self._sig.update(self.value)
                if self._sig.is_ready:
                    self.signal = self._sig.value
        self._prev_close = close
        self._n += 1
        self.is_ready = self._n >= self._warmup


# ═════════════════════════════════════════════════════════════════════════════
class MeanReversionTSIAlgorithm(QCAlgorithm):

    def Initialize(self):
        # ── Backtest: 5 years ──
        self.SetStartDate(2020, 4, 1)
        self.SetEndDate(2025, 4, 1)
        self.SetCash(100000)

        # ── Universe: 20 liquid large-cap names ──
        tickers = [
            # ETFs — broad market
            "SPY", "QQQ", "IWM", "DIA",
            # Sector ETFs
            "XLF", "XLK", "XLE", "XLV", "XLI", "XLC",
            # Mega-cap stocks
            "AAPL", "MSFT", "AMZN", "GOOGL", "META",
            "NVDA", "JPM", "JNJ", "UNH", "PG",
        ]

        self.symbols = []
        for t in tickers:
            sym = self.AddEquity(t, Resolution.Daily).Symbol
            self.symbols.append(sym)

        self.SetBenchmark("SPY")
        self.SetBrokerageModel(BrokerageName.InteractiveBrokersBrokerage,
                               AccountType.Margin)

        # ── Parameters ──
        self.tsi_entry = 0.0           # TSI must be negative
        self.rsi_entry = 20.0          # RSI(2) must be below this
        self.rsi_exit = 70.0           # RSI(2) above this = exit
        self.stop_atr_mult = 1.5       # Stop in ATR multiples
        self.target_atr_mult = 2.5     # Target in ATR multiples
        self.max_hold = 8              # Calendar days max hold
        self.min_hold = 2              # [F1] Min bars before indicator exit
        self.max_positions = 5         # [F2] Max concurrent positions
        self.alloc_pct = 0.20          # [F3] 20% per slot = 100% max

        # ── Indicators (per symbol) ──
        self.tsi_ind = {}
        self.rsi_ind = {}
        self.atr_ind = {}

        # ── Trade state (per symbol) ──
        self.entry_price = {}
        self.entry_date = {}
        self.entry_bar = {}            # [F1] bar count at entry
        self.stop_price = {}
        self.target_price = {}
        self.awaiting_fill = {}

        # ── Global bar counter ──
        self.bar_count = 0

        for sym in self.symbols:
            self.tsi_ind[sym] = TSI(25, 13, 7)
            self.rsi_ind[sym] = self.RSI(sym, 2, MovingAverageType.Wilders,
                                          Resolution.Daily)
            self.atr_ind[sym] = self.ATR(sym, 14, MovingAverageType.Wilders,
                                          Resolution.Daily)
            self.awaiting_fill[sym] = False

        # TSI needs ~46 bars; warmup of 50 lets both TSI and ATR(14) get ready
        self.SetWarmUp(50, Resolution.Daily)

    # =========================================================================
    # OnData
    # =========================================================================
    def OnData(self, data):
        # ── ALWAYS update TSI (including during warmup) ──
        for sym in self.symbols:
            if sym in data.Bars:
                self.tsi_ind[sym].update(float(data.Bars[sym].Close))

        if self.IsWarmingUp:
            return

        self.bar_count += 1

        # ── Phase 1: Process ALL exits first ──
        for sym in self.symbols:
            if not self.Portfolio[sym].Invested:
                continue
            if sym not in data.Bars:
                continue
            if not self._ready(sym):
                continue
            self._check_exit(sym, data.Bars[sym])

        # ── Phase 2: Collect and rank entry candidates, then execute top N ──
        open_slots = self.max_positions - self._count_positions()
        if open_slots <= 0:
            return

        candidates = []
        for sym in self.symbols:
            if self.Portfolio[sym].Invested:
                continue
            if sym not in data.Bars:
                continue
            if not self._ready(sym):
                continue
            score = self._score_entry(sym, data.Bars[sym])
            if score is not None:
                candidates.append((score, sym, data.Bars[sym]))

        # [F4] Sort by RSI ascending — most oversold first (best candidates)
        candidates.sort(key=lambda x: x[0])

        for score, sym, bar in candidates[:open_slots]:
            self._execute_entry(sym, bar)

    # =========================================================================
    # ENTRY SCORING — returns RSI value if entry conditions met, else None
    # =========================================================================
    def _score_entry(self, sym, bar):
        """
        Check entry conditions. Return RSI(2) value as a score if conditions
        are met (lower = more oversold = higher priority). Return None if
        conditions not met.

        Conditions:
          1) TSI < 0 and TSI < signal — negative momentum, still declining
          2) RSI(2) < 20 — short-term deeply oversold
        """
        tsi = self.tsi_ind[sym]
        rsi_val = self.rsi_ind[sym].Current.Value
        atr_val = float(self.atr_ind[sym].Current.Value)

        if atr_val <= 0:
            return None

        tsi_ok = tsi.value < self.tsi_entry and tsi.value < tsi.signal
        rsi_ok = rsi_val < self.rsi_entry

        if tsi_ok and rsi_ok:
            return rsi_val    # Lower RSI = more oversold = better candidate
        return None

    # =========================================================================
    # ENTRY EXECUTION
    # =========================================================================
    def _execute_entry(self, sym, bar):
        close = float(bar.Close)
        atr_val = float(self.atr_ind[sym].Current.Value)

        if atr_val <= 0 or close <= 0:
            return

        portfolio_val = float(self.Portfolio.TotalPortfolioValue)
        shares = int((portfolio_val * self.alloc_pct) / close)
        if shares <= 0:
            return

        self.MarketOrder(sym, shares)
        self.awaiting_fill[sym] = True

        # Preliminary state — corrected in OnOrderEvent
        self.entry_price[sym] = close
        self.entry_date[sym] = self.Time.date()
        self.entry_bar[sym] = self.bar_count
        self.stop_price[sym] = close - (self.stop_atr_mult * atr_val)
        self.target_price[sym] = close + (self.target_atr_mult * atr_val)

    # =========================================================================
    # EXIT
    # =========================================================================
    def _check_exit(self, sym, bar):
        """
        Exit when ANY condition fires:

        Always active (from bar 1):
          - Stop-loss:  close <= stop
          - Take-profit: close >= target

        Active after min_hold bars [F1]:
          - TSI crossed above signal (momentum reversing)
          - RSI(2) > 70 (short-term overbought, bounce done)

        Always active:
          - Max hold days exceeded
        """
        tsi = self.tsi_ind[sym]
        rsi_val = self.rsi_ind[sym].Current.Value
        close = float(bar.Close)
        atr_val = float(self.atr_ind[sym].Current.Value)

        entry_dt = self.entry_date.get(sym)
        days_held = (self.Time.date() - entry_dt).days if entry_dt else 0
        bars_held = self.bar_count - self.entry_bar.get(sym, self.bar_count)

        reason = None

        # ── Always active: stop-loss ──
        stop = self.stop_price.get(sym, 0)
        if stop > 0 and close <= stop:
            reason = f"STOP {close:.2f}<={stop:.2f}"

        # ── Always active: take-profit ──
        tgt = self.target_price.get(sym, float('inf'))
        if close >= tgt:
            reason = f"TARGET {close:.2f}>={tgt:.2f}"

        # ── Always active: max hold ──
        if days_held >= self.max_hold:
            reason = f"TIME {days_held}d"

        # ── Only after min_hold bars [F1]: indicator-based exits ──
        if bars_held >= self.min_hold and reason is None:
            # TSI crossed above its signal line
            if tsi.value > tsi.signal and tsi.prev_value <= tsi.prev_signal:
                reason = f"TSI_CROSS {tsi.value:.1f}"

            # RSI(2) overbought
            if rsi_val > self.rsi_exit:
                reason = f"RSI_OB {rsi_val:.1f}"

        # ── Trailing stop: ratchet up once in profit ──
        if atr_val > 0 and sym in self.entry_price:
            ep = self.entry_price[sym]
            high = float(bar.High)
            if high > ep + atr_val:
                trail = high - (self.stop_atr_mult * atr_val)
                if trail > self.stop_price.get(sym, 0):
                    self.stop_price[sym] = trail

        if reason:
            self.Liquidate(sym)
            ep = self.entry_price.get(sym, close)
            pnl = (close - ep) / ep * 100 if ep > 0 else 0
            self.Debug(f"{self.Time.date()} EXIT {sym.Value} "
                       f"{reason} bars={bars_held} pnl={pnl:.1f}%")
            self._clear_state(sym)

    # =========================================================================
    # OnOrderEvent — correct stops from actual fill
    # =========================================================================
    def OnOrderEvent(self, orderEvent):
        if orderEvent.Status != OrderStatus.Filled:
            return
        sym = orderEvent.Symbol
        if orderEvent.FillQuantity > 0 and self.awaiting_fill.get(sym, False):
            fill = float(orderEvent.FillPrice)
            atr_val = float(self.atr_ind[sym].Current.Value)
            self.entry_price[sym] = fill
            if atr_val > 0:
                self.stop_price[sym] = fill - (self.stop_atr_mult * atr_val)
                self.target_price[sym] = fill + (self.target_atr_mult * atr_val)
            self.awaiting_fill[sym] = False

    # =========================================================================
    # Charting
    # =========================================================================
    def OnEndOfDay(self, symbol):
        if self.IsWarmingUp:
            return
        # Only plot once per day (when SPY's end-of-day fires)
        spy_sym = [s for s in self.symbols if s.Value == "SPY"]
        if spy_sym and symbol == spy_sym[0]:
            self.Plot("Portfolio", "Value", self.Portfolio.TotalPortfolioValue)
            self.Plot("Positions", "Count", self._count_positions())

    # =========================================================================
    # Helpers
    # =========================================================================
    def _ready(self, sym):
        return (self.tsi_ind[sym].is_ready
                and self.rsi_ind[sym].IsReady
                and self.atr_ind[sym].IsReady)

    def _count_positions(self):
        return sum(1 for sym in self.symbols if self.Portfolio[sym].Invested)

    def _clear_state(self, sym):
        self.entry_price.pop(sym, None)
        self.entry_date.pop(sym, None)
        self.entry_bar.pop(sym, None)
        self.stop_price.pop(sym, None)
        self.target_price.pop(sym, None)