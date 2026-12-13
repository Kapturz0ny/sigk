
## Full pipeline

```bash
python -m src.data.download
python -m src.data.prepare

python -m src.train.train --stage edge
python -m src.train.train --stage refine

python -m src.evaluate
```