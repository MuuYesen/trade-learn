"""How long live order records are kept after an order is closed, everywhere in TradeLearn (the trading log, its recovery
index and the live broker's order history). Longer than any adapter's start-up reconciliation look-back (MT5 24 h)."""
ORDER_RETENTION_SECONDS = 3 * 24 * 3600
