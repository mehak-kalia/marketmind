from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_delivery_pct: float = 0.0
    brokerage_intraday_pct: float = 0.0003
    brokerage_cap: float = 20.0
    stt_delivery_buy: float = 0.001
    stt_delivery_sell: float = 0.001
    stt_intraday_sell: float = 0.00025
    exchange_txn: float = 0.0000297
    sebi: float = 0.000001
    stamp_delivery_buy: float = 0.00015
    stamp_intraday_buy: float = 0.00003
    gst: float = 0.18
    dp_charge_sell: float = 15.34

    @classmethod
    def from_config(cls, cfg: dict) -> "CostModel":
        return cls(**cfg["costs"])

    def compute(self, side: str, value: float, mode: str) -> dict:
        """Charges (INR) for one order of traded `value`. Slippage is modelled separately in the engine."""
        if side not in ("buy", "sell"):
            raise ValueError(side)
        if mode not in ("delivery", "intraday"):
            raise ValueError(mode)

        if mode == "delivery":
            brokerage = value * self.brokerage_delivery_pct
            stt = value * (self.stt_delivery_buy if side == "buy" else self.stt_delivery_sell)
            stamp = value * self.stamp_delivery_buy if side == "buy" else 0.0
            dp = self.dp_charge_sell if side == "sell" else 0.0
        else:
            brokerage = min(value * self.brokerage_intraday_pct, self.brokerage_cap)
            stt = value * self.stt_intraday_sell if side == "sell" else 0.0
            stamp = value * self.stamp_intraday_buy if side == "buy" else 0.0
            dp = 0.0

        exch = value * self.exchange_txn
        sebi = value * self.sebi
        gst = self.gst * (brokerage + exch + sebi)
        total = brokerage + stt + stamp + dp + exch + sebi + gst
        return {"brokerage": brokerage, "stt": stt, "stamp": stamp, "dp": dp, "exchange": exch,
                "sebi": sebi, "gst": gst, "total": total}