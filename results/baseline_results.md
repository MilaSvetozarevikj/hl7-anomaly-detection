# Baseline results (test split)

## Message-level detection

|               |   precision |   recall |    f1 |   pr_auc |      tp |    fp |      fn |       tn |
|:--------------|------------:|---------:|------:|---------:|--------:|------:|--------:|---------:|
| rules         |       1.000 |    0.738 | 0.849 |    0.802 | 544.000 | 0.000 | 193.000 | 2262.000 |
| random_forest |       0.992 |    0.963 | 0.977 |    0.998 | 710.000 | 6.000 |  27.000 | 2256.000 |

Random Forest on the validation split: F1 = 0.983, PR-AUC = 0.999
Rule validator: correct location for 100.0% of the errors it detected

## Recall per error type

|                  |   rules |   random_forest |   test_messages |
|:-----------------|--------:|----------------:|----------------:|
| missing_required |    0.71 |            1.00 |           89.00 |
| bad_date_format  |    1.00 |            1.00 |           95.00 |
| invalid_code     |    1.00 |            0.99 |           94.00 |
| segment_order    |    1.00 |            1.00 |           95.00 |
| truncated        |    1.00 |            1.00 |           90.00 |
| bad_delimiter    |    1.00 |            1.00 |           88.00 |
| inconsistent     |    0.20 |            0.82 |           93.00 |
| out_of_range     |    0.00 |            0.90 |           93.00 |

## Top 15 Random Forest features

|                        |   importance |
|:-----------------------|-------------:|
| obx_relative_max       |        0.059 |
| obx_relative_min       |        0.044 |
| position_PID           |        0.036 |
| position_EVN           |        0.031 |
| n_segments             |        0.030 |
| PID7_digits            |        0.027 |
| position_OBR           |        0.024 |
| obx_non_numeric_values |        0.024 |
| position_PV1           |        0.021 |
| MSH9_value=ADT^A01     |        0.021 |
| MSH9_value=ADT^A08     |        0.021 |
| position_OBX           |        0.018 |
| PID8_len               |        0.018 |
| PID7_len               |        0.016 |
| MSH7_digits            |        0.015 |
