# Datasets

Put train/validation/test split files here:

- `train.json`
- `validation.json`
- `test.json`

The split definitions are stored in `split_ids.json` and can be regenerated from the root CMPhysBench JSON with:

```bash
python workspace/tools/build_dataset_splits.py
```

`workspace/config.json` defaults to `workspace/datasets/train.json`.
