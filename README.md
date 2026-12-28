

## Web app

Simple end-user view at `/` (Today's picks, How it decided); the full research console is at `/lab`.

```bash
pip install -r requirements.txt
python -m scripts.serve            # opens http://127.0.0.1:8000
```

Pages: Overview (data health, update buttons), Run a backtest, Results (compare, gate audit), Articles (quotes
highlighted or flagged), Read articles (runs the model in the background with a pause so your Mac can breathe),
Hypotheses H1-H6, Today's signals (+ paper log), Settings. The **Demo data** switch uses synthetic prices/news and a
word-list stand-in ("rule-demo", not an LLM) so everything works without Ollama.

Typical real-data order: Overview > Update prices > Import news > Read articles (small batches) > Run a backtest.
Tip: `python -m scripts.recheck_quotes` re-scores stored answers with the current (fragment-aware) quote check.
