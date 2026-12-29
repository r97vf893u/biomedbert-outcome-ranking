# Results

## Test split

| metric          |   lexical |   pretrained |   model |   ceiling |
|:----------------|----------:|-------------:|--------:|----------:|
| reciprocal_rank |   0.4242  |      0.4958  |  0.8385 |    1      |
| success_at_1    |   0.2008  |      0.2691  |  0.759  |    1      |
| recall_at_1     |   0.04708 |      0.06334 |  0.1902 |    0.2645 |
| success_at_3    |   0.5737  |      0.6672  |  0.9025 |    1      |
| recall_at_3     |   0.1621  |      0.2088  |  0.4591 |    0.6929 |
| success_at_5    |   0.7326  |      0.798   |  0.9409 |    1      |
| recall_at_5     |   0.2565  |      0.3154  |  0.6203 |    0.9174 |
| success_at_10   |   0.864   |      0.9094  |  0.9805 |    1      |
| recall_at_10    |   0.4139  |      0.5313  |  0.8167 |    0.9993 |

## Source of rank one misses

| source   |   lexical |   pretrained |   model |
|:---------|----------:|-------------:|--------:|
| area     |       164 |          143 |     205 |
| random   |       154 |          123 |     183 |
| self     |      1075 |         1008 |      32 |

## Mean reciprocal rank by area share of the pool

| area share   |   lexical |   pretrained |   model |   outcomes |
|:-------------|----------:|-------------:|--------:|-----------:|
| all          |    0.4294 |       0.4973 |  0.8117 |        428 |
| none         |    0.4214 |       0.4901 |  0.8937 |        658 |
| part         |    0.4238 |       0.5005 |  0.8008 |        657 |

## Cohort

| stage                                         |   count |
|:----------------------------------------------|--------:|
| trials matching the registry query            |   34202 |
| trials with a primary outcome                 |   33153 |
| trials citing one result publication          |   17647 |
| trials whose publication no other trial cites |   15813 |
| trials sampled                                |   10000 |
| primary outcomes                              |   18105 |
| publications with an abstract retrieved       |    9759 |
| publications with a labeled results section   |    6660 |
| sentences segmented                           |  118383 |
| outcomes with a candidate pool                |   11457 |

## Candidate pools

| split      |   outcomes |   no_usable_abstract |   no_results_section |   pooled |
|:-----------|-----------:|---------------------:|---------------------:|---------:|
| train      |      12593 |                  282 |                 4410 |     7901 |
| validation |       2790 |                   52 |                  925 |     1813 |
| test       |       2722 |                   59 |                  920 |     1743 |

## Paired bootstrap over trials, model against lexical

| metric          |   mean_model |   mean_lexical |   delta |     low |   high |   p_value |   p_holm |
|:----------------|-------------:|---------------:|--------:|--------:|-------:|----------:|---------:|
| reciprocal_rank |       0.8385 |        0.4242  |  0.4143 | 0.385   | 0.4402 | 0.0004998 | 0.004498 |
| success_at_1    |       0.759  |        0.2008  |  0.5582 | 0.5118  | 0.5991 | 0.0004998 | 0.004498 |
| recall_at_1     |       0.1902 |        0.04708 |  0.1431 | 0.1302  | 0.1562 | 0.0004998 | 0.004498 |
| success_at_3    |       0.9025 |        0.5737  |  0.3287 | 0.2941  | 0.362  | 0.0004998 | 0.004498 |
| recall_at_3     |       0.4591 |        0.1621  |  0.297  | 0.2736  | 0.3185 | 0.0004998 | 0.004498 |
| success_at_5    |       0.9409 |        0.7326  |  0.2083 | 0.1801  | 0.2345 | 0.0004998 | 0.004498 |
| recall_at_5     |       0.6203 |        0.2565  |  0.3637 | 0.3408  | 0.3857 | 0.0004998 | 0.004498 |
| success_at_10   |       0.9805 |        0.864   |  0.1165 | 0.09264 | 0.1436 | 0.0004998 | 0.004498 |
| recall_at_10    |       0.8167 |        0.4139  |  0.4028 | 0.3821  | 0.4231 | 0.0004998 | 0.004498 |

## Paired bootstrap over trials, model against pretrained

| metric          |   mean_model |   mean_pretrained |   delta |     low |    high |   p_value |   p_holm |
|:----------------|-------------:|------------------:|--------:|--------:|--------:|----------:|---------:|
| reciprocal_rank |       0.8385 |           0.4958  | 0.3427  | 0.3126  | 0.3723  | 0.0004998 | 0.004498 |
| success_at_1    |       0.759  |           0.2691  | 0.49    | 0.445   | 0.5337  | 0.0004998 | 0.004498 |
| recall_at_1     |       0.1902 |           0.06334 | 0.1268  | 0.113   | 0.1409  | 0.0004998 | 0.004498 |
| success_at_3    |       0.9025 |           0.6672  | 0.2352  | 0.2016  | 0.2697  | 0.0004998 | 0.004498 |
| recall_at_3     |       0.4591 |           0.2088  | 0.2502  | 0.2286  | 0.2714  | 0.0004998 | 0.004498 |
| success_at_5    |       0.9409 |           0.798   | 0.1429  | 0.1175  | 0.1683  | 0.0004998 | 0.004498 |
| recall_at_5     |       0.6203 |           0.3154  | 0.3048  | 0.2825  | 0.3262  | 0.0004998 | 0.004498 |
| success_at_10   |       0.9805 |           0.9094  | 0.07114 | 0.04851 | 0.09593 | 0.0004998 | 0.004498 |
| recall_at_10    |       0.8167 |           0.5313  | 0.2853  | 0.265   | 0.3056  | 0.0004998 | 0.004498 |

## Exact McNemar test, one outcome per trial, model against lexical

| metric        |   trials |   only_model |   only_lexical |    p_value |     p_holm |
|:--------------|---------:|-------------:|---------------:|-----------:|-----------:|
| success_at_1  |      996 |          655 |             22 | 3.899e-163 | 1.559e-162 |
| success_at_3  |      996 |          361 |             15 | 3.315e-87  | 9.946e-87  |
| success_at_5  |      996 |          208 |             11 | 2.702e-48  | 5.404e-48  |
| success_at_10 |      996 |           99 |              4 | 9.079e-25  | 9.079e-25  |

## Exact McNemar test, one outcome per trial, model against pretrained

| metric        |   trials |   only_model |   only_pretrained |    p_value |     p_holm |
|:--------------|---------:|-------------:|------------------:|-----------:|-----------:|
| success_at_1  |      996 |          587 |                23 | 1.438e-142 | 5.752e-142 |
| success_at_3  |      996 |          271 |                14 | 6.559e-63  | 1.968e-62  |
| success_at_5  |      996 |          134 |                14 | 9.192e-26  | 1.838e-25  |
| success_at_10 |      996 |           54 |                 4 | 3.17e-12   | 3.17e-12   |
