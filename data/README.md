# Public Data

Raw public datasets are not included in this anonymous artifact because they are
large and should be obtained from their official sources. The artifact includes
compact derived CSV files under `Result/public/` that are sufficient to
reproduce the paper's public-data result tables and guardrail figure.

To regenerate these compact files from local raw copies, use:

```bash
python experiments/public_preprocessors.py --dataset kuairec \
  --input /path/to/KuaiRec/big_matrix.csv --out-dir Result/public/kuairec

python experiments/public_preprocessors.py --dataset letor \
  --input /path/to/LETOR/OHSUMED/Data/Fold1/testset.txt \
  --out-dir Result/public/letor_ohsumed
```

The same preprocessor accepts MSLR-style LETOR text files via
`--dataset mslr`.
