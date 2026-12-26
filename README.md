# Intraday Characteristics and the Cross-Section of Intraday Stock Returns

Replication of Fred Liu and Lars Stentoft, "Intraday Characteristics and the Cross-Section of
Intraday Stock Returns" (December 9, 2026).

The code builds the paper's 174 firm-specific intraday characteristics and 13 calendar variables
from tick-level trades and quotes, and evaluates how they predict five- to thirty-minute returns.

```bash
pip install -r requirements.txt
cp .env.example .env            # then enter the two API keys
python -m pytest -m "not market_data"
```
