## Table 5: grouped benchmark

| Method | family_macro_mae | r2 | rmse | sample_weighted_mae |
|---|---:|---:|---:|---:|
| Raw-660 | 4.958 | 0.9848 | 7.681 | 5.091 |
| Tucker-120 | 5.141 | 0.98399 | 7.882 | 5.261 |
| Tucker-240 | 4.943 | 0.98485 | 7.669 | 5.075 |
| HDMR-240 | 4.983 | 0.98445 | 7.769 | 5.128 |
| EMPR-240 | 5.686 | 0.98044 | 8.713 | 5.818 |
| PCA-240 | 7.633 | 0.96538 | 11.592 | 7.9 |

## Table 7: OOD

| Method | held_out_angle | six_fold_mean |
|---|---:|---:|
| Raw-660 | 7.739 | 6.123 |
| Tucker-240 | 7.786 | 6.014 |
| HDMR-240 | 6.671 | 6.202 |
| EMPR-240 | 8.941 | 7.581 |
| PCA-240 | 14.175 | 8.33 |
| Parameter-only | 5.301 | 7.537 |

## Table 8: tail metrics

| Method | bias | maximum | p95 | p99 |
|---|---:|---:|---:|---:|
| Raw-660 | -0.213 | 142.332 | 16.275 | 26.512 |
| Tucker-240 | -0.186 | 141.952 | 16.291 | 26.635 |
| HDMR-240 | -0.193 | 147.505 | 16.529 | 26.892 |

## Table 9: representation cost

| Method | bytes | inputs | seconds | shared_values |
|---|---:|---:|---:|---:|
| Raw-660 | 2640 | 660 | 8.111 | 12 |
| Tucker-240 | 960 | 240 | 5.019 | 218 |
| HDMR-240 | 960 | 240 | 5.417 | 19120 |
| PCA-240 | 960 | 240 | 4.854 | 159072 |
