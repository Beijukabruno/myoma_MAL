## Per-source test results

| metric | test · mendeley | test · ufuv |
|---|---|---|
| AP50 | 0.968 | 0.490 |
| AP75 | 0.696 | 0.096 |
| AP50-95 | 0.613 | 0.183 |
| precision | 0.970 | 0.554 |
| recall (sensitivity) | 0.977 | 0.481 |
| F1 | 0.974 | 0.515 |
| FP / image | 0.030 | 0.588 |
| FROC CPM | 0.985 | 0.560 |
| TP mean IoU | 0.822 | 0.548 |

## Comparison with the v1 detector (Mendeley only)

| test set | model | AP50 | AP50-95 | precision | recall | F1 | FP / image |
|---|---|---|---|---|---|---|---|
| all | v1 (Mendeley only) | 0.461 | 0.241 | 0.887 | 0.344 | 0.495 | 0.056 |
| all | v2 (v2_yolo26s_640_data) | 0.729 | 0.376 | 0.709 | 0.649 | 0.677 | 0.342 |
| mendeley | v1 (Mendeley only) | 0.978 | 0.589 | 0.962 | 0.955 | 0.958 | 0.037 |
| mendeley | v2 (v2_yolo26s_640_data) | 0.968 | 0.613 | 0.970 | 0.977 | 0.974 | 0.030 |
| ufuv | v1 (Mendeley only) | 0.093 | 0.025 | 0.400 | 0.031 | 0.058 | 0.071 |
| ufuv | v2 (v2_yolo26s_640_data) | 0.490 | 0.183 | 0.554 | 0.481 | 0.515 | 0.588 |
