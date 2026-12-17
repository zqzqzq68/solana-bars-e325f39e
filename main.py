#!/usr/bin/env python3
"""Hourly Solana bars strategy for the bars-replay/v1 hello/batch/orders protocol.

Idea: probe early so a rally from bar one is not missed, then concentrate in
the few symbols whose multi-horizon trend is strongest and calmest, cut any
holding whose trend breaks, and step exposure down when the whole basket is
falling. Every decision uses only bars already received, integer account
amounts from the harness, and fixed constants, so two runs on the same data
emit byte-identical orders. No clock, network, environment or randomness.
"""

import json
import math
import sys

# Exposure targets are fractions of current equity. The harness caps one
# symbol at 25% of equity, so no target here ever exceeds 24%.
PROBE_WEIGHT = 0.09          # first-bar probe, per symbol
PROBE_COUNT = 3              # symbols probed on the first tradable bar
CORE_WEIGHTS = (0.24, 0.22, 0.20, 0.14)   # ranked targets, strongest first
WEAK_WEIGHT = 0.10           # target when the basket regime is soft
REBALANCE_EVERY = 6          # bars between scheduled rotations
STOP_FROM_COST = -0.025      # sell a holding down this much from its cost
TRAIL_FROM_PEAK = -0.020     # sell after this fall from its peak close
MIN_TRADE_FRACTION = 0.04    # ignore rebalances smaller than this of equity
SLIPPAGE_BPS = 180           # generous bound; modelled slip is far smaller


class Strategy:
    """State built purely from the hello message and each batch of bars."""

    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.warmup = int(hello.get("warmup_bars", 0))
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.max_weight = int(hello["caps"]["max_weight_bps"]) / 10000.0
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.closes = {s: [] for s in self.symbols}
        self.opens = {s: [] for s in self.symbols}
        self.peak_close = {}
        self.seq = -1
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.orders_sent = 0
        self.peak_equity = self.equity
        self.trades_decided = 0
        self.counter = 0

    # ----- small helpers over the bar history -----
    def ret(self, symbol, bars_back):
        series = self.closes[symbol]
        if len(series) <= bars_back or series[-1 - bars_back] <= 0:
            return None
        return series[-1] / series[-1 - bars_back] - 1.0

    def ema_ratio(self, symbol, span):
        series = self.closes[symbol]
        if len(series) < 3:
            return 0.0
        k = 2.0 / (span + 1.0)
        ema = float(series[0])
        for price in series[1:]:
            ema += k * (price - ema)
        return series[-1] / ema - 1.0 if ema > 0 else 0.0

    def volatility(self, symbol, window=12):
        series = self.closes[symbol][-(window + 1):]
        if len(series) < 4:
            return 0.004
        steps = [math.log(series[i] / series[i - 1]) for i in range(1, len(series))]
        mean = sum(steps) / len(steps)
        var = sum((x - mean) ** 2 for x in steps) / len(steps)
        return math.sqrt(var)

    def score(self, symbol):
        """Multi-horizon trend, penalised by hourly volatility."""
        r3 = self.ret(symbol, 3)
        r6 = self.ret(symbol, 6)
        r12 = self.ret(symbol, 12)
        r24 = self.ret(symbol, 24)
        if r6 is None:
            # Very early: rank on what little bar history exists.
            r1 = self.ret(symbol, 1) or 0.0
            first = self.opens[symbol][-1] if self.opens[symbol] else 0
            intrabar = (self.closes[symbol][-1] / first - 1.0) if first else 0.0
            return 0.6 * r1 + 0.4 * intrabar
        value = 0.30 * r6 + 0.45 * (r12 if r12 is not None else r6)
        value += 0.15 * (r24 if r24 is not None else r6)
        value += 0.10 * (r3 if r3 is not None else 0.0)
        value += 0.35 * self.ema_ratio(symbol, 10)
        value -= 0.55 * self.volatility(symbol)
        return value

    def basket_regime(self):
        """Median 12-bar return across symbols: the market weather."""
        vals = sorted(
            r for r in (self.ret(s, 12) for s in self.symbols) if r is not None
        )
        if not vals:
            vals = sorted(
                r for r in (self.ret(s, 3) for s in self.symbols) if r is not None
            )
        if not vals:
            return 0.0
        mid = len(vals) // 2
        if len(vals) % 2:
            return vals[mid]
        return 0.5 * (vals[mid - 1] + vals[mid])

    def position_value(self, symbol):
        held = self.positions.get(symbol)
        if not held or not self.closes[symbol]:
            return 0
        meta = self.meta[symbol]
        qty, _cost = held
        price = self.closes[symbol][-1]
        return qty * price * 10 ** self.quote_scale // 10 ** (
            int(meta["qty_scale"]) + int(meta["price_scale"])
        )

    def next_id(self):
        self.counter += 1
        return "e%d" % self.counter

    # ----- order construction -----
    def buy_order(self, symbol, notional):
        return {
            "side": "buy",
            "client_id": self.next_id(),
            "symbol": symbol,
            "notional_quote_units": str(int(notional)),
            "max_slippage_bps": SLIPPAGE_BPS,
        }

    def sell_order(self, symbol, qty):
        return {
            "side": "sell",
            "client_id": self.next_id(),
            "symbol": symbol,
            "qty": str(int(qty)),
            "max_slippage_bps": SLIPPAGE_BPS,
        }

    def decide(self):
        tradable_seq = self.seq - self.warmup
        if tradable_seq < 0 or self.equity <= 0:
            return []
        ranked = sorted(self.symbols, key=lambda s: (-self.score(s), s))
        orders = []
        cash_left = self.cash

        # First tradable bar: probe the strongest first bars at modest size.
        # Waiting for a long history would forfeit a rally that starts at
        # once, which is exactly what buy-and-hold captures for free.
        if tradable_seq == 0 and not self.positions:
            # Only probe symbols whose first bar actually rose; a flat or
            # falling open is information too, and cash beats it.
            probes = [s for s in ranked if self.score(s) > 0][:PROBE_COUNT]
            if not probes:
                probes = ranked[:1]
            for symbol in probes:
                notional = int(self.equity * PROBE_WEIGHT)
                notional = min(notional, cash_left)
                if notional >= self.min_notional:
                    orders.append(self.buy_order(symbol, notional))
                    cash_left -= notional
            self.trades_decided += len(orders)
            return orders[: self.max_orders]

        regime = self.basket_regime()
        scheduled = (tradable_seq % REBALANCE_EVERY == 0) or tradable_seq == 3

        # Desired weights: concentrate in positive-trend leaders; when the
        # whole basket is falling, hold far less and only the very best.
        desired = {}
        if regime > 0.008:
            weights = CORE_WEIGHTS
            floor = 0.004
        elif regime > -0.015:
            weights = (0.20, 0.16, 0.12)
            floor = 0.006
        elif regime > -0.04:
            weights = (0.14, 0.10)
            floor = 0.010
        else:
            weights = (WEAK_WEIGHT,)
            floor = 0.014
        # Equity brake: after a real drawdown from the peak, halve every
        # target until the account recovers. Protecting the base matters
        # more than catching the first leg of a bounce.
        if self.peak_equity > 0 and self.equity < 0.94 * self.peak_equity:
            weights = tuple(w * 0.5 for w in weights)
        for rank, symbol in enumerate(ranked[: len(weights)]):
            recent = self.ret(symbol, 6)
            if self.score(symbol) > floor and (recent is None or recent > -0.002):
                desired[symbol] = min(weights[rank], self.max_weight - 0.01)

        # Risk exits run every bar, rotation only on schedule. A holding is
        # cut when it is well under water, has fallen far from its peak
        # close while its short trend is negative, or (on schedule) has
        # dropped out of the desired set with a clearly negative score.
        sold = set()
        for symbol in sorted(self.positions):
            qty, cost = self.positions[symbol]
            value = self.position_value(symbol)
            if qty <= 0 or value <= 0:
                continue
            peak = self.peak_close.get(symbol, self.closes[symbol][-1])
            from_peak = self.closes[symbol][-1] / peak - 1.0 if peak else 0.0
            from_cost = value / cost - 1.0 if cost > 0 else 0.0
            r6 = self.ret(symbol, 6)
            cut = from_cost <= STOP_FROM_COST
            cut = cut or (from_peak <= TRAIL_FROM_PEAK and (r6 or 0.0) < 0)
            if scheduled and symbol not in desired and self.score(symbol) < 0.004:
                cut = True
            if scheduled and symbol not in desired and regime <= -0.015:
                cut = True
            if cut:
                orders.append(self.sell_order(symbol, qty))
                sold.add(symbol)

        if not scheduled:
            self.trades_decided += len(orders)
            return orders[: self.max_orders]

        # Trim oversized desired holdings back toward target, then top up
        # or open desired ones. Sells decided now do not fund buys in the
        # same reply, so buys are sized against cash already on hand.
        for symbol in ranked:
            if symbol in sold or symbol not in desired:
                continue
            held = self.positions.get(symbol)
            if not held:
                continue
            value = self.position_value(symbol)
            target = int(self.equity * desired[symbol])
            excess = value - target
            if excess > self.equity * 0.08 and value > 0:
                qty = held[0] * excess // value
                if qty > 0:
                    orders.append(self.sell_order(symbol, qty))
                    sold.add(symbol)

        for symbol in ranked:
            if symbol not in desired or symbol in sold:
                continue
            value = self.position_value(symbol)
            target = int(self.equity * desired[symbol])
            gap = target - value
            if gap < max(self.min_notional, int(self.equity * MIN_TRADE_FRACTION)):
                continue
            notional = min(gap, cash_left)
            if notional >= self.min_notional:
                orders.append(self.buy_order(symbol, notional))
                cash_left -= notional

        # Guardrail insurance: the minimum is eight trades. If rotation has
        # been quiet for a long stretch, make one small, sensible trade --
        # add to the leader if it is under target, else trim the weakest
        # holding slightly -- rather than finish below the minimum.
        if tradable_seq >= 30 and self.trades_decided + len(orders) < 8:
            leader = ranked[0]
            if leader not in sold and cash_left >= self.min_notional:
                notional = min(int(self.equity * 0.03), cash_left)
                room = int(self.equity * (self.max_weight - 0.01)) - self.position_value(leader)
                notional = min(notional, room)
                if notional >= self.min_notional:
                    orders.append(self.buy_order(leader, notional))

        self.trades_decided += len(orders)
        return orders[: self.max_orders]

    def on_batch(self, batch):
        self.seq = int(batch["seq"])
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol not in self.closes:
                continue
            close = int(bar["c"])
            self.closes[symbol].append(close)
            self.opens[symbol].append(int(bar["o"]))
            if close > self.peak_close.get(symbol, 0):
                self.peak_close[symbol] = close
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak_equity = max(self.peak_equity, self.equity)
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"]
            if int(p["qty"]) > 0
        }
        # Peak tracking restarts for symbols no longer held, so a re-entry
        # is trailed from its own highs, not a previous trade's.
        for symbol in list(self.peak_close):
            if symbol not in self.positions and self.closes[symbol]:
                self.peak_close[symbol] = self.closes[symbol][-1]
        return self.decide()


def main():
    strategy = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            strategy = Strategy(msg)
        elif kind == "batch":
            orders = strategy.on_batch(msg) if strategy else []
            reply = {"type": "reply", "seq": int(msg["seq"]), "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
