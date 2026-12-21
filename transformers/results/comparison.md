# Results — ranked by macro_f1

_Last updated: 2026-04-10 10:52_

| # | Experiment | Model | LR | Ep | weighted_f1 | macro_f1 | micro_f1 | hamming | time |
|---|---|---|---|---|---|---|---|---|---|
| \* | e6-roberta | roberta-base | — | — | 0.5661 | 0.5252 | 0.5678 | 0.0367 | — |
| 2 | e7-distilbert | distilbert-base-uncased | — | — | 0.5737 | 0.5197 | 0.5665 | 0.0392 | — |
| 3 | e6-distilbert | distilbert-base-uncased | — | — | 0.5726 | 0.5149 | 0.5622 | 0.0411 | — |
| 4 | e7-bert | bert-base-uncased | — | — | 0.5704 | 0.5065 | 0.5663 | 0.0375 | — |
| 5 | e6-bert | bert-base-uncased | — | — | 0.5759 | 0.5006 | 0.5654 | 0.0406 | — |
| 6 | e4-distilbert | distilbert-base-uncased | 5e-05 | 5 | 0.5726 | 0.4994 | 0.5511 | 0.0474 | 345s |
| 7 | e4-roberta | roberta-base | 5e-05 | 5 | 0.5669 | 0.4898 | 0.5391 | 0.0519 | 665s |
| 8 | e4-bert | bert-base-uncased | 5e-05 | 5 | 0.5688 | 0.4879 | 0.5490 | 0.0471 | 649s |
| 9 | e5-roberta | roberta-base | 5e-05 | 5 | 0.5767 | 0.4867 | 0.5892 | 0.0311 | 668s |
| 10 | e5-distilbert | distilbert-base-uncased | 5e-05 | 5 | 0.5680 | 0.4794 | 0.5792 | 0.0319 | 338s |
| 11 | e5-bert | bert-base-uncased | 5e-05 | 5 | 0.5716 | 0.4715 | 0.5804 | 0.0324 | 643s |
| 12 | e2-bert | bert-base-uncased | 5e-05 | 5 | 0.5452 | 0.4450 | 0.4983 | 0.0631 | 650s |
| 13 | e2-distilbert | distilbert-base-uncased | 5e-05 | 5 | 0.5428 | 0.4389 | 0.4929 | 0.0657 | 345s |
| 14 | e2-roberta | roberta-base | 5e-05 | 5 | 0.5322 | 0.4171 | 0.4684 | 0.0751 | 670s |
| 15 | e3-distilbert | distilbert-base-uncased | 3e-05 | 5 | 0.5263 | 0.4037 | 0.4611 | 0.0767 | 344s |
| 16 | e3-roberta | roberta-base | 2e-05 | 5 | 0.5177 | 0.3880 | 0.4418 | 0.0864 | 667s |
| 17 | e1-bert | bert-base-uncased | 5e-05 | 3 | 0.5186 | 0.3871 | 0.4453 | 0.0841 | 397s |
| 18 | e3-bert | bert-base-uncased | 2e-05 | 5 | 0.5166 | 0.3867 | 0.4454 | 0.0837 | 649s |
| 19 | e1-distilbert | distilbert-base-uncased | 5e-05 | 3 | 0.5132 | 0.3818 | 0.4391 | 0.0855 | 209s |
| 20 | e1-roberta | roberta-base | 5e-05 | 3 | 0.5128 | 0.3770 | 0.4334 | 0.0897 | 402s |

> Best: e6-roberta  |  macro_f1 lead over #2: 0.0055  |  Marginal difference — consider inference speed and deployment constraints.