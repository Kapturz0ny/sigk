# Project 4 - Compression

## Full pipeline

```bash
makedir -p data/raw
hf download --type dataset --local-dir data/raw MichielBontenbal/ModelNet10_small
python -m src.mesh.operations

python -m src.train.train --stage edge
python -m src.train.train --stage refine

python -m src.evaluate
```
