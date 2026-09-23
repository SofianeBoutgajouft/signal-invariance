                            
from AlgorithmImports import *
from datetime import timedelta, datetime


class InstitutionalLiquidityEngine(QCAlgorithm):

    def Initialize(self):

        # ==========================================================
        # BACKTEST / LIVE SETTINGS
        # ==========================================================
        self.SetStartDate(2015, 1, 1)
        self.SetCash(100000)
        self.SetAccountCurrency("USD")

        self.SetBrokerageModel(
            BrokerageName.QuantConnectBrokerage,
            AccountType.Margin
        )

        self.Settings.FreePortfolioValuePercentage = 0.05
        self.Settings.RebalancePortfolioOnInsightChanges = False
        self.Settings.RebalancePortfolioOnSecurityChanges = False
        self.Transactions.MarketOrderFillTimeout = timedelta(seconds=10)

        # ==========================================================
        # RISK SETTINGS
        # ==========================================================
        self.riskPercent = 1.5
        self.posSizeLimit = 20.0
        self.leverage = 3.0

        self.maxConsecutiveLosses = 4
        self.cooldownDays = 3

        # ==========================================================
        # SMALL STOP BOOST SETTINGS
        # ==========================================================
        self.smallStopAtrThreshold = 1.0   # stop is considered "small" if <= 1 ATR
        self.smallStopSizeBoost =  80.0   # +80% size

        # ==========================================================
        # STRATEGY SETTINGS
        # ==========================================================
        self.swingLen = 5

        self.atrLen = 14
        self.adxLen = 14

        self.fibStart = 0.60
        self.fibEnd = 0.68
        self.fibExt = 1.618

        self.impulseATR = 0.8
        self.slATR = 1.0
        self.trailATR = 0.5

        self.baseAdxTrend = 18.0

        self.tp1RR = 3.0
        self.tp1Pct = 0.25

        self.tp2RR = 8.0
        self.tp2Pct = 0.30

        self.regimeEmaLen = 200
        self.regimeAtrLongLen = 50
        self.volThreshold = 0.75

        # ==========================================================
        # SYMBOLS
        # ==========================================================
        tickers = ["BTCUSD", "ETHUSD", "XRPUSD", "SOLUSD"]
        self.symbols = []

        for ticker in tickers:
            sec = self.AddCrypto(ticker, Resolution.Minute, Market.Coinbase)
            sec.SetLeverage(self.leverage)
            self.symbols.append(sec.Symbol)

        # ==========================================================
        # MULTI-SYMBOL STATE
        # ==========================================================
        self.atr = {}
        self.adx = {}
        self.regimeEma = {}
        self.atrLong = {}

        self.window = {}
        self.lastHigh = {}
        self.lastLow = {}

        self.trend = {}
        self.longReady = {}
        self.shortReady = {}

        self.impulseHigh = {}
        self.impulseLow = {}

        self.longSL = {}
        self.shortSL = {}

        self.longTP = {}
        self.shortTP = {}

        self.entryPrice = {}
        self.entryRiskDistance = {}
        self.entryQty = {}

        self.tp1_taken = {}
        self.tp2_taken = {}

        self.consecutiveLosses = {}
        self.cooldownUntil = {}

        self.lastBarTime = {}

        # ==========================================================
        # INDICATORS + CONSOLIDATORS
        # ==========================================================
        self.consolidators = {}

        for symbol in self.symbols:
            self.atr[symbol] = AverageTrueRange(self.atrLen, MovingAverageType.Simple)
            self.adx[symbol] = AverageDirectionalIndex(self.adxLen)
            self.regimeEma[symbol] = ExponentialMovingAverage(self.regimeEmaLen)
            self.atrLong[symbol] = AverageTrueRange(self.regimeAtrLongLen, MovingAverageType.Simple)

            self.window[symbol] = RollingWindow[TradeBar](self.swingLen * 2 + 1)

            self.lastHigh[symbol] = None
            self.lastLow[symbol] = None
            self.trend[symbol] = 0
            self.longReady[symbol] = False
            self.shortReady[symbol] = False

            self.impulseHigh[symbol] = None
            self.impulseLow[symbol] = None

            self.longSL[symbol] = None
            self.shortSL[symbol] = None
            self.longTP[symbol] = None
            self.shortTP[symbol] = None

            self.entryPrice[symbol] = None
            self.entryRiskDistance[symbol] = None
            self.entryQty[symbol] = 0.0

            self.tp1_taken[symbol] = False
            self.tp2_taken[symbol] = False

            self.consecutiveLosses[symbol] = 0
            self.cooldownUntil[symbol] = datetime.min
            self.lastBarTime[symbol] = datetime.min

            consolidator = TradeBarConsolidator(timedelta(hours=4))
            consolidator.DataConsolidated += self.OnConsolidatedBar
            self.SubscriptionManager.AddConsolidator(symbol, consolidator)

            self.RegisterIndicator(symbol, self.atr[symbol], consolidator)
            self.RegisterIndicator(symbol, self.adx[symbol], consolidator)
            self.RegisterIndicator(symbol, self.regimeEma[symbol], consolidator)
            self.RegisterIndicator(symbol, self.atrLong[symbol], consolidator)

            self.consolidators[symbol] = consolidator

        self.SetWarmUp(timedelta(days=60), Resolution.Minute)

        self.Debug("Institutional Liquidity Engine initialized on BTCUSD, ETHUSD, XRPUSD, SOLUSD @ 4h.")

    # ==========================================================
    # CONSOLIDATED 4-HOUR BAR HANDLER
    # ==========================================================
    def OnConsolidatedBar(self, sender, bar: TradeBar):
        symbol = bar.Symbol

        self.window[symbol].Add(bar)

        if self.lastBarTime[symbol] == bar.EndTime:
            return
        self.lastBarTime[symbol] = bar.EndTime

        if not self.window[symbol].IsReady:
            return

        if not (
            self.atr[symbol].IsReady and
            self.adx[symbol].IsReady and
            self.regimeEma[symbol].IsReady and
            self.atrLong[symbol].IsReady
        ):
            return

        if self.IsWarmingUp:
            return

        close_val = bar.Close
        open_val = bar.Open
        high_val = bar.High
        low_val = bar.Low

        atr_val = float(self.atr[symbol].Current.Value)
        adx_val = float(self.adx[symbol].Current.Value)
        ema_val = float(self.regimeEma[symbol].Current.Value)
        atr_long_val = float(self.atrLong[symbol].Current.Value)

        # ==========================================================
        # MARKET REGIME
        # ==========================================================
        isTrending = adx_val > self.baseAdxTrend

        volatility_ratio = atr_val / atr_long_val if atr_long_val > 0 else 1.0
        market_has_liquidity = volatility_ratio >= self.volThreshold

        allow_longs = True
        allow_shorts = True

        if self.Time < self.cooldownUntil[symbol]:
            allow_longs = False
            allow_shorts = False
        else:
            if close_val < ema_val and adx_val > (self.baseAdxTrend * 1.5):
                allow_longs = False
            elif close_val > ema_val and adx_val > (self.baseAdxTrend * 1.5):
                allow_shorts = False

        # ==========================================================
        # PIVOT DETECTION
        # ==========================================================
        candidate_idx = self.swingLen
        candidate_bar = self.window[symbol][candidate_idx]

        is_pivot_high = True
        is_pivot_low = True

        for idx in range(self.window[symbol].Count):
            if idx == candidate_idx:
                continue

            b = self.window[symbol][idx]

            if b.High >= candidate_bar.High:
                is_pivot_high = False

            if b.Low <= candidate_bar.Low:
                is_pivot_low = False

        if is_pivot_high:
            self.lastHigh[symbol] = candidate_bar.High

        if is_pivot_low:
            self.lastLow[symbol] = candidate_bar.Low

        # ==========================================================
        # IMPULSE DETECTION
        # ==========================================================
        bullImpulse = (
            close_val > open_val and
            (close_val - open_val) > (atr_val * self.impulseATR)
        )

        bearImpulse = (
            close_val < open_val and
            (open_val - close_val) > (atr_val * self.impulseATR)
        )

        bullBOS = (
            self.lastHigh[symbol] is not None and
            close_val > self.lastHigh[symbol] and
            bullImpulse
        )

        bearBOS = (
            self.lastLow[symbol] is not None and
            close_val < self.lastLow[symbol] and
            bearImpulse
        )

        if bullBOS and isTrending and market_has_liquidity:
            self.trend[symbol] = 1
            self.impulseLow[symbol] = low_val
            self.impulseHigh[symbol] = high_val
            self.longReady[symbol] = True
            self.shortReady[symbol] = False

        elif bearBOS and isTrending and market_has_liquidity:
            self.trend[symbol] = -1
            self.impulseHigh[symbol] = high_val
            self.impulseLow[symbol] = low_val
            self.shortReady[symbol] = True
            self.longReady[symbol] = False

        if self.trend[symbol] == 1 and self.longReady[symbol]:
            self.impulseHigh[symbol] = max(
                self.impulseHigh[symbol] if self.impulseHigh[symbol] is not None else high_val,
                high_val
            )

        elif self.trend[symbol] == -1 and self.shortReady[symbol]:
            self.impulseLow[symbol] = min(
                self.impulseLow[symbol] if self.impulseLow[symbol] is not None else low_val,
                low_val
            )

        if self.impulseHigh[symbol] is None or self.impulseLow[symbol] is None:
            self.ManageOpenPosition(symbol, bar, atr_val)
            return

        # ==========================================================
        # FIBONACCI ZONES
        # ==========================================================
        wave_size = self.impulseHigh[symbol] - self.impulseLow[symbol]
        if wave_size <= 0:
            self.ManageOpenPosition(symbol, bar, atr_val)
            return

        bullZoneTop = self.impulseHigh[symbol] - (wave_size * self.fibStart)
        bullZoneBottom = self.impulseHigh[symbol] - (wave_size * self.fibEnd)

        bearZoneBottom = self.impulseLow[symbol] + (wave_size * self.fibStart)
        bearZoneTop = self.impulseLow[symbol] + (wave_size * self.fibEnd)

        bullExtTarget = self.impulseLow[symbol] + (wave_size * self.fibExt)
        bearExtTarget = self.impulseHigh[symbol] - (wave_size * self.fibExt)

        # ==========================================================
        # LIQUIDITY SWEEP CONFIRMATION
        # ==========================================================
        liquidityBuffer = atr_val * 1.5

        proxBullLiquidity = (
            low_val <= bullZoneTop + liquidityBuffer and
            low_val >= bullZoneTop - liquidityBuffer
        )

        proxBearLiquidity = (
            high_val >= bearZoneBottom - liquidityBuffer and
            high_val <= bearZoneBottom + liquidityBuffer
        )

        bullSweep = proxBullLiquidity and (low_val < bullZoneTop)
        bearSweep = proxBearLiquidity and (high_val > bearZoneBottom)

        bullReturnToZone = (
            bullSweep and
            close_val > bullZoneBottom and
            close_val > open_val
        )

        bearReturnToZone = (
            bearSweep and
            close_val < bearZoneTop and
            close_val < open_val
        )

        bullConfirm = bullReturnToZone and bullImpulse
        bearConfirm = bearReturnToZone and bearImpulse

        # ==========================================================
        # POSITION MANAGEMENT
        # ==========================================================
        invested = self.Portfolio[symbol].Invested

        if invested:
            self.ManageOpenPosition(symbol, bar, atr_val)
            return

        # ==========================================================
        # ENTRY CONDITIONS
        # ==========================================================
        if self.longReady[symbol] and allow_longs and bullConfirm:
            stop_price = min(
                bullZoneBottom - (atr_val * self.slATR),
                self.GetRecentLow(symbol, 3) - (atr_val * self.slATR)
            )

            if stop_price < close_val:
                qty = self.CalculateRiskQuantity(symbol, close_val, stop_price, atr_val, isLong=True)

                if qty > 0:
                    self.MarketOrder(symbol, qty, tag="LONG ENTRY")
                    self.entryPrice[symbol] = close_val
                    self.entryRiskDistance[symbol] = close_val - stop_price
                    self.entryQty[symbol] = qty
                    self.longSL[symbol] = stop_price
                    self.longTP[symbol] = bullExtTarget
                    self.shortSL[symbol] = None
                    self.tp1_taken[symbol] = False
                    self.tp2_taken[symbol] = False
                    self.shortReady[symbol] = False
                    self.longReady[symbol] = False

        elif self.shortReady[symbol] and allow_shorts and bearConfirm:
            stop_price = max(
                bearZoneTop + (atr_val * self.slATR),
                self.GetRecentHigh(symbol, 3) + (atr_val * self.slATR)
            )

            if stop_price > close_val:
                qty = self.CalculateRiskQuantity(symbol, close_val, stop_price, atr_val, isLong=False)

                if qty > 0:
                    self.MarketOrder(symbol, -qty, tag="SHORT ENTRY")
                    self.entryPrice[symbol] = close_val
                    self.entryRiskDistance[symbol] = stop_price - close_val
                    self.entryQty[symbol] = qty
                    self.shortSL[symbol] = stop_price
                    self.shortTP[symbol] = bearExtTarget
                    self.longSL[symbol] = None
                    self.tp1_taken[symbol] = False
                    self.tp2_taken[symbol] = False
                    self.longReady[symbol] = False
                    self.shortReady[symbol] = False

    # ==========================================================
    # OPEN POSITION MANAGEMENT
    # ==========================================================
    def ManageOpenPosition(self, symbol, bar: TradeBar, atr_val: float):

        close_val = bar.Close
        high_val = bar.High
        low_val = bar.Low

        position = self.Portfolio[symbol]
        qty = float(position.Quantity)

        if qty == 0:
            return

        # ======================================================
        # LONG POSITION
        # ======================================================
        if qty > 0:

            if (
                not self.tp1_taken[symbol] and
                self.entryPrice[symbol] is not None and
                self.entryRiskDistance[symbol] is not None
            ):
                tp1_price = self.entryPrice[symbol] + (self.entryRiskDistance[symbol] * self.tp1RR)

                if high_val >= tp1_price:
                    qty_to_close = round(min(self.entryQty[symbol] * self.tp1Pct, qty), 6)

                    if qty_to_close > 0:
                        self.MarketOrder(symbol, -qty_to_close, tag="TP1 LONG")
                        self.tp1_taken[symbol] = True
                        self.longSL[symbol] = self.entryPrice[symbol]

            if (
                not self.tp2_taken[symbol] and
                self.entryPrice[symbol] is not None and
                self.entryRiskDistance[symbol] is not None
            ):
                tp2_price = self.entryPrice[symbol] + (self.entryRiskDistance[symbol] * self.tp2RR)

                if high_val >= tp2_price:
                    qty_to_close = round(min(self.entryQty[symbol] * self.tp2Pct, qty), 6)

                    if qty_to_close > 0:
                        self.MarketOrder(symbol, -qty_to_close, tag="TP2 LONG")
                        self.tp2_taken[symbol] = True

            longTrail = self.GetRecentLow(symbol, 3) - (atr_val * self.trailATR)
            self.longSL[symbol] = longTrail if self.longSL[symbol] is None else max(self.longSL[symbol], longTrail)

            bullFailure = False
            if self.impulseHigh[symbol] is not None and self.impulseLow[symbol] is not None:
                wave_size = self.impulseHigh[symbol] - self.impulseLow[symbol]
                bullZoneBottom = self.impulseHigh[symbol] - (wave_size * self.fibEnd)
                bullFailure = close_val < bullZoneBottom

            if self.longSL[symbol] is not None and low_val <= self.longSL[symbol]:
                self.Liquidate(symbol, "LONG STOP LOSS")

                if not self.tp1_taken[symbol]:
                    self.consecutiveLosses[symbol] += 1

                self.CheckCircuitBreaker(symbol)
                self.ResetTradeTracking(symbol)
                return

            if self.longTP[symbol] is not None and high_val >= self.longTP[symbol]:
                self.Liquidate(symbol, "LONG FINAL TP")
                self.consecutiveLosses[symbol] = 0
                self.ResetTradeTracking(symbol)
                return

            if bullFailure:
                self.Liquidate(symbol, "LONG FAILURE")

                if not self.tp1_taken[symbol]:
                    self.consecutiveLosses[symbol] += 1

                self.CheckCircuitBreaker(symbol)
                self.ResetTradeTracking(symbol)
                return

        # ======================================================
        # SHORT POSITION
        # ======================================================
        elif qty < 0:

            abs_qty = abs(qty)

            if (
                not self.tp1_taken[symbol] and
                self.entryPrice[symbol] is not None and
                self.entryRiskDistance[symbol] is not None
            ):
                tp1_price = self.entryPrice[symbol] - (self.entryRiskDistance[symbol] * self.tp1RR)

                if low_val <= tp1_price:
                    qty_to_close = round(min(self.entryQty[symbol] * self.tp1Pct, abs_qty), 6)

                    if qty_to_close > 0:
                        self.MarketOrder(symbol, qty_to_close, tag="TP1 SHORT")
                        self.tp1_taken[symbol] = True
                        self.shortSL[symbol] = self.entryPrice[symbol]

            if (
                not self.tp2_taken[symbol] and
                self.entryPrice[symbol] is not None and
                self.entryRiskDistance[symbol] is not None
            ):
                tp2_price = self.entryPrice[symbol] - (self.entryRiskDistance[symbol] * self.tp2RR)

                if low_val <= tp2_price:
                    qty_to_close = round(min(self.entryQty[symbol] * self.tp2Pct, abs_qty), 6)

                    if qty_to_close > 0:
                        self.MarketOrder(symbol, qty_to_close, tag="TP2 SHORT")
                        self.tp2_taken[symbol] = True

            shortTrail = self.GetRecentHigh(symbol, 3) + (atr_val * self.trailATR)
            self.shortSL[symbol] = shortTrail if self.shortSL[symbol] is None else min(self.shortSL[symbol], shortTrail)

            bearFailure = False
            if self.impulseHigh[symbol] is not None and self.impulseLow[symbol] is not None:
                wave_size = self.impulseHigh[symbol] - self.impulseLow[symbol]
                bearZoneTop = self.impulseLow[symbol] + (wave_size * self.fibEnd)
                bearFailure = close_val > bearZoneTop

            if self.shortSL[symbol] is not None and high_val >= self.shortSL[symbol]:
                self.Liquidate(symbol, "SHORT STOP LOSS")

                if not self.tp1_taken[symbol]:
                    self.consecutiveLosses[symbol] += 1

                self.CheckCircuitBreaker(symbol)
                self.ResetTradeTracking(symbol)
                return

            if self.shortTP[symbol] is not None and low_val <= self.shortTP[symbol]:
                self.Liquidate(symbol, "SHORT FINAL TP")
                self.consecutiveLosses[symbol] = 0
                self.ResetTradeTracking(symbol)
                return

            if bearFailure:
                self.Liquidate(symbol, "SHORT FAILURE")

                if not self.tp1_taken[symbol]:
                    self.consecutiveLosses[symbol] += 1

                self.CheckCircuitBreaker(symbol)
                self.ResetTradeTracking(symbol)
                return

    # ==========================================================
    # HELPERS
    # ==========================================================
    def CalculateRiskQuantity(self, symbol, entry_price, stop_price, atr_val, isLong=True):
        risk_distance = abs(entry_price - stop_price)
        if risk_distance <= 0:
            return 0.0

        risk_capital = self.Portfolio.TotalPortfolioValue * (self.riskPercent / 100.0)
        qty_by_risk = risk_capital / risk_distance

        max_notional = self.Portfolio.TotalPortfolioValue * (self.posSizeLimit / 100.0) * self.leverage
        qty_by_notional = max_notional / entry_price if entry_price > 0 else 0.0

        qty = min(qty_by_risk, qty_by_notional)

        # boost size by 80% when stop is small
        if atr_val > 0 and risk_distance <= (atr_val * self.smallStopAtrThreshold):
            qty *= self.smallStopSizeBoost

        if qty <= 0:
            return 0.0

        return round(qty, 6)

    def GetRecentLow(self, symbol, lookback):
        w = self.window[symbol]
        count = min(lookback, w.Count)
        lowest = None

        for i in range(count):
            low = float(w[i].Low)
            if lowest is None or low < lowest:
                lowest = low

        return lowest if lowest is not None else float(w[0].Low)

    def GetRecentHigh(self, symbol, lookback):
        w = self.window[symbol]
        count = min(lookback, w.Count)
        highest = None

        for i in range(count):
            high = float(w[i].High)
            if highest is None or high > highest:
                highest = high

        return highest if highest is not None else float(w[0].High)

    def CheckCircuitBreaker(self, symbol):
        if self.consecutiveLosses[symbol] >= self.maxConsecutiveLosses:
            self.cooldownUntil[symbol] = self.Time + timedelta(days=self.cooldownDays)
            self.consecutiveLosses[symbol] = 0
            self.Debug(f"{symbol.Value} circuit breaker activated until {self.cooldownUntil[symbol]}")

    def ResetTradeTracking(self, symbol):
        self.longSL[symbol] = None
        self.shortSL[symbol] = None
        self.longTP[symbol] = None
        self.shortTP[symbol] = None

        self.entryPrice[symbol] = None
        self.entryRiskDistance[symbol] = None
        self.entryQty[symbol] = 0.0

        self.tp1_taken[symbol] = False
        self.tp2_taken[symbol] = False

        self.impulseHigh[symbol] = None
        self.impulseLow[symbol] = None

        self.trend[symbol] = 0
        self.longReady[symbol] = False
        self.shortReady[symbol] = False
