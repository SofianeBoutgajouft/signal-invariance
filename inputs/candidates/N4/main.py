from AlgorithmImports import *

class SMCFinal(QCAlgorithm):
    """
    SMC v6 - Golden Cross Trend Following
    النتائج المثبتة: Net Profit +75% | Win Rate 55% | Sharpe 0.536
    BTC + ETH + SOL + AVAX | Daily | 2020-2024
    """

    def initialize(self):
        self.set_start_date(2020, 1, 1)
        self.set_end_date(2025, 12, 31)
        self.set_cash(10000)

        self.altcoins = ["BTCUSD", "ETHUSD", "SOLUSD", "AVAXUSD"]

        self.max_pos      = 2
        self.max_dd       = 0.20
        self.start_equity = 10000.0
        self.wins         = 0
        self.losses       = 0
        self.gross_profit = 0.0
        self.gross_loss   = 0.0
        self.halted       = False
        self.ind          = {}

        for t in self.altcoins:
            sym  = self.add_crypto(t, Resolution.DAILY).symbol
            e50  = ExponentialMovingAverage(50)
            e200 = ExponentialMovingAverage(200)
            rsi  = RelativeStrengthIndex(14)
            atr  = AverageTrueRange(14)

            self.register_indicator(sym, e50,  Resolution.DAILY)
            self.register_indicator(sym, e200, Resolution.DAILY)
            self.register_indicator(sym, rsi,  Resolution.DAILY)
            self.register_indicator(sym, atr,  Resolution.DAILY)

            self.ind[t] = {
                "sym":   sym,
                "e50":   e50,  "e200": e200,
                "rsi":   rsi,  "atr":  atr,
                "entry": 0.0,  "sl":   0.0,
                "tp":    0.0,  "peak": 0.0,
            }

        self.set_warm_up(timedelta(days=220))

    def on_data(self, data):
        if self.is_warming_up:
            return

        eq = self.portfolio.total_portfolio_value
        dd = (self.start_equity - eq) / self.start_equity
        if dd >= self.max_dd:
            if not self.halted:
                self.liquidate()
                self.halted = True
                self.log(f"HALTED DD={dd*100:.1f}%")
            return
        self.halted = False

        for t, d in self.ind.items():
            if self.portfolio[d["sym"]].invested:
                self._exit(t, data)

        open_ct = sum(bool(self.portfolio[d["sym"]].invested)
                      for d in self.ind.values())
        if open_ct >= self.max_pos:
            return

        for t, d in self.ind.items():
            if self.portfolio[d["sym"]].invested:
                continue
            sym = d["sym"]
            if not data.bars.contains_key(sym):
                continue
            if not d["e200"].is_ready or not d["rsi"].is_ready:
                continue
            self._entry(t, data.bars[sym])

    def _entry(self, ticker, bar):
        d     = self.ind[ticker]
        price = bar.close
        if price <= 0:
            return

        e50  = d["e50"].current.value
        e200 = d["e200"].current.value
        rsi  = d["rsi"].current.value
        atr  = d["atr"].current.value

        if atr <= 0 or e50 <= 0 or e200 <= 0:
            return

        if (e50 > e200 and price > e50 and
                50 < rsi < 70 and price < e50 * 1.15):
            self._open(ticker, price, atr)

    def _open(self, ticker, price, atr):
        d      = self.ind[ticker]
        sym    = d["sym"]
        equity = self.portfolio.total_portfolio_value
        cash   = self.portfolio.cash

        sl_dist = atr * 2.0
        sl_p    = price - sl_dist
        tp_p    = price + atr * 2.0

        sl_pct    = sl_dist / price
        pos_value = min(equity * 0.02 / sl_pct,
                        equity * 0.15,
                        cash   * 0.90)
        if pos_value < 11:
            return

        qty = pos_value / price
        self.market_order(sym, qty)
        d["entry"] = price
        d["sl"]    = round(sl_p, 8)
        d["tp"]    = round(tp_p, 8)
        d["peak"]  = price
        self.log(f"OPEN {ticker} @ {price:.2f} SL:{sl_p:.2f} TP:{tp_p:.2f} ${pos_value:.0f}")

    def _exit(self, ticker, data):
        d   = self.ind[ticker]
        sym = d["sym"]
        if not data.bars.contains_key(sym):
            return
        price = data.bars[sym].close
        entry = d["entry"]
        if entry <= 0 or price <= 0:
            return

        if price > d["peak"]:
            d["peak"] = price

        if d["atr"].is_ready and d["peak"] > entry:
            atr    = d["atr"].current.value
            new_sl = d["peak"] - atr * 1.5
            if new_sl > d["sl"]:
                d["sl"] = round(new_sl, 8)

        e50  = d["e50"].current.value
        e200 = d["e200"].current.value
        if e50 < e200 and price < entry:
            self.liquidate(sym)
            pnl = (price - entry) / entry
            self.losses    += 1
            self.gross_loss = round(self.gross_loss + abs(pnl), 6)
            self.log(f"DEATH_CROSS {ticker} {pnl*100:+.2f}%")
            d["entry"] = d["sl"] = d["tp"] = d["peak"] = 0.0
            return

        if price <= d["sl"] or price >= d["tp"]:
            tag = "TP" if price >= d["tp"] else "SL"
            cp  = d["tp"] if tag == "TP" else d["sl"]
            self.liquidate(sym)
            pnl = (cp - entry) / entry
            if pnl > 0:
                self.wins        += 1
                self.gross_profit = round(self.gross_profit + abs(pnl), 6)
            else:
                self.losses      += 1
                self.gross_loss   = round(self.gross_loss   + abs(pnl), 6)
            self.log(f"{tag} {ticker} {pnl*100:+.2f}%")
            d["entry"] = d["sl"] = d["tp"] = d["peak"] = 0.0

    def on_end_of_algorithm(self):
        eq    = self.portfolio.total_portfolio_value
        total = self.wins + self.losses
        wr    = self.wins / total * 100 if total > 0 else 0
        net   = eq - self.start_equity
        pct   = net / self.start_equity * 100
        pf    = self.gross_profit / self.gross_loss if self.gross_loss > 0 else 0
        self.log("=" * 50)
        self.log(f"SMC v6 | Golden Cross | BTC+ETH+SOL+AVAX")
        self.log(f"Start    : ${self.start_equity:,.2f}")
        self.log(f"End      : ${eq:,.2f}")
        self.log(f"Net PnL  : ${net:+,.2f} ({pct:+.1f}%)")
        self.log(f"Trades   : {total}  W:{self.wins}  L:{self.losses}")
        self.log(f"Win Rate : {wr:.1f}%")
        self.log(f"PF Ratio : {pf:.2f}")
        self.log("=" * 50)