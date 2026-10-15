from dataclasses import dataclass, field

from marketmind.strategy import Signal


@dataclass
class PortfolioState:
    equity: float
    cash: float
    gross_value: float
    n_positions: int
    held: set
    new_trades_today: int
    peak_equity: float


@dataclass
class GateResult:
    allowed: bool
    notional: float = 0.0
    reasons: list = field(default_factory=list)


class RiskGate:
    def __init__(self, risk_cfg: dict):
        self.c = risk_cfg

    def check(self, sig: Signal, state: PortfolioState, ann_vol, adv_value, min_notional: float = 5_000.0) -> GateResult:
        c, why = self.c, []

        if sig.score <= 0:
            return GateResult(False, 0.0, ["blocked:long_only (score<=0)"])
        if abs(sig.score) < c["min_abs_score"]:
            why.append(f"blocked:weak_score({abs(sig.score):.2f}<{c['min_abs_score']})")
        if sig.confidence < c["min_confidence"]:
            why.append(f"blocked:low_confidence({sig.confidence:.2f}<{c['min_confidence']})")
        if sig.symbol in state.held:
            why.append("blocked:already_held")
        if state.n_positions >= c["max_positions"]:
            why.append(f"blocked:max_positions({c['max_positions']})")
        if state.new_trades_today >= c["max_new_trades_per_day"]:
            why.append(f"blocked:max_new_trades_today({c['max_new_trades_per_day']})")
        if state.peak_equity > 0 and state.equity < state.peak_equity * (1 - c["drawdown_halt"]):
            why.append(f"blocked:drawdown_halt(>{c['drawdown_halt']:.0%} below peak)")
        if ann_vol is None:
            why.append("blocked:insufficient_history")
        elif ann_vol > c["max_annual_vol"]:
            why.append(f"blocked:volatility({ann_vol:.2f}>{c['max_annual_vol']})")
        if why:
            return GateResult(False, 0.0, why)

        strength = min(1.0, abs(sig.score)) * sig.confidence
        notional = state.equity * c["per_position_weight"] * strength
        scaled = []

        if adv_value is not None and adv_value > 0:
            cap = adv_value * c["max_adv_pct"]
            if notional > cap:
                notional = cap
                scaled.append(f"scaled:adv_cap(Rs{cap:,.0f})")
        room = state.equity * c["max_gross_exposure"] - state.gross_value
        if notional > room:
            notional = max(room, 0.0)
            scaled.append("scaled:gross_exposure_room")
        if notional > state.cash:
            notional = max(state.cash, 0.0)
            scaled.append("scaled:cash")

        if notional < min_notional:
            return GateResult(False, 0.0, scaled + [f"blocked:insufficient_capacity(Rs{notional:,.0f})"])
        return GateResult(True, notional, ["passed"] + scaled)