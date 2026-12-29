# Tables recomputed from the stored verdicts

Test set: 500 rows from 174 prompts

## Table 2. Accuracy and F1, 500 rows

| Model | Accuracy | 95% CI | F1 | 95% CI |
|---|---|---|---|---|
| kimi-k2 | 0.570 | [0.505, 0.635] | 0.726 | [0.671, 0.776] |
| gpt-oss-120b | 0.508 | [0.438, 0.576] | 0.674 | [0.610, 0.731] |
| grpo_complexity | 0.502 | [0.430, 0.572] | 0.668 | [0.601, 0.728] |
| grpo_hybrid | 0.498 | [0.429, 0.563] | 0.665 | [0.601, 0.720] |
| grpo_rar_implicit (December round) | 0.490 | [0.420, 0.558] | 0.658 | [0.591, 0.716] |
| grpo_rar_explicit (December round) | 0.478 | [0.409, 0.545] | 0.647 | [0.581, 0.705] |
| medgemma-27b | 0.448 | [0.378, 0.518] | 0.619 | [0.548, 0.682] |
| gemma3-12b | 0.442 | [0.373, 0.512] | 0.613 | [0.543, 0.677] |
| phi4-14b | 0.442 | [0.370, 0.514] | 0.613 | [0.540, 0.679] |
| llama4-scout | 0.432 | [0.365, 0.499] | 0.603 | [0.535, 0.666] |
| llama33-70b | 0.398 | [0.335, 0.461] | 0.569 | [0.502, 0.631] |
| medgemma-4b | 0.396 | [0.324, 0.467] | 0.567 | [0.489, 0.636] |
| llama4-maverick | 0.390 | [0.322, 0.458] | 0.561 | [0.487, 0.628] |
| base | 0.362 | [0.296, 0.429] | 0.532 | [0.457, 0.600] |
| sft (December round) | 0.332 | [0.268, 0.398] | 0.498 | [0.423, 0.569] |
| medgemma1.5-4b | 0.322 | [0.258, 0.388] | 0.487 | [0.411, 0.559] |

## Table 3. Gain over the base model of the same round

| Model | Accuracy | relative | F1 | relative |
|---|---|---|---|---|
| grpo_complexity | +0.140 | +38.7% | +0.137 | +25.7% |
| grpo_hybrid | +0.136 | +37.6% | +0.133 | +25.1% |
| grpo_rar_implicit | +0.114 | +30.3% | +0.111 | +20.3% |
| grpo_rar_explicit | +0.102 | +27.1% | +0.100 | +18.4% |
| sft | -0.044 | -11.7% | -0.048 | -8.8% |

## Supplementary Table 10. Our models, December round

| Model A | Model B | A minus B | P | P (Holm) |
|---|---|---|---|---|
| grpo_hybrid | base | 0.146 [0.085, 0.208] | 0.0001 | 0.0014 |
| grpo_complexity | base | 0.116 [0.057, 0.176] | 0.0006 | 0.0054 |
| grpo_rar_implicit | base | 0.114 [0.046, 0.183] | 0.0017 | 0.0136 |
| grpo_rar_explicit | base | 0.102 [0.037, 0.168] | 0.0033 | 0.0231 |
| sft | base | -0.044 [-0.113, 0.026] | 0.2549 | 1.0000 |
| grpo_hybrid | sft | 0.190 [0.130, 0.253] | 0.0001 | 0.0014 |
| grpo_complexity | sft | 0.160 [0.102, 0.220] | 0.0001 | 0.0014 |
| grpo_rar_implicit | sft | 0.158 [0.099, 0.216] | 0.0001 | 0.0014 |
| grpo_rar_explicit | sft | 0.146 [0.084, 0.209] | 0.0001 | 0.0014 |
| grpo_hybrid | grpo_rar_implicit | 0.032 [-0.023, 0.089] | 0.3050 | 1.0000 |
| grpo_hybrid | grpo_rar_explicit | 0.044 [-0.008, 0.096] | 0.1233 | 0.7397 |
| grpo_complexity | grpo_rar_implicit | 0.002 [-0.048, 0.055] | 1.0000 | 1.0000 |
| grpo_complexity | grpo_rar_explicit | 0.014 [-0.039, 0.069] | 0.6664 | 1.0000 |
| grpo_hybrid | grpo_complexity | 0.030 [-0.026, 0.087] | 0.3300 | 1.0000 |

## Supplementary Table 11. Main round, all 27 comparisons

| Model A | Model B | A minus B | P | P (Holm) |
|---|---|---|---|---|
| grpo_complexity | grpo_hybrid | 0.004 [-0.050, 0.058] | 0.9383 | 1.0000 |
| grpo_hybrid | base | 0.136 [0.080, 0.191] | 0.0001 | 0.0027 |
| grpo_hybrid | gemma3-12b | 0.056 [-0.006, 0.118] | 0.0862 | 0.5214 |
| grpo_hybrid | gpt-oss-120b | -0.010 [-0.074, 0.055] | 0.8173 | 1.0000 |
| grpo_hybrid | kimi-k2 | -0.072 [-0.130, -0.014] | 0.0197 | 0.2364 |
| grpo_hybrid | llama33-70b | 0.100 [0.038, 0.159] | 0.0025 | 0.0400 |
| grpo_hybrid | llama4-maverick | 0.108 [0.045, 0.170] | 0.0012 | 0.0204 |
| grpo_hybrid | llama4-scout | 0.066 [0.008, 0.124] | 0.0355 | 0.3905 |
| grpo_hybrid | medgemma-27b | 0.050 [-0.014, 0.117] | 0.1609 | 0.6509 |
| grpo_hybrid | medgemma-4b | 0.102 [0.037, 0.167] | 0.0043 | 0.0645 |
| grpo_hybrid | medgemma1.5-4b | 0.176 [0.107, 0.247] | 0.0001 | 0.0027 |
| grpo_hybrid | phi4-14b | 0.056 [0.000, 0.113] | 0.0600 | 0.4800 |
| grpo_hybrid | qwen3-14b | 0.136 [0.063, 0.209] | 0.0004 | 0.0080 |
| grpo_hybrid | qwen3-30b | 0.222 [0.147, 0.298] | 0.0001 | 0.0027 |
| grpo_complexity | base | 0.140 [0.082, 0.198] | 0.0001 | 0.0027 |
| grpo_complexity | gemma3-12b | 0.060 [-0.004, 0.123] | 0.0745 | 0.5214 |
| grpo_complexity | gpt-oss-120b | -0.006 [-0.066, 0.056] | 0.8936 | 1.0000 |
| grpo_complexity | kimi-k2 | -0.068 [-0.130, -0.004] | 0.0356 | 0.3905 |
| grpo_complexity | llama33-70b | 0.104 [0.047, 0.160] | 0.0010 | 0.0180 |
| grpo_complexity | llama4-maverick | 0.112 [0.054, 0.170] | 0.0006 | 0.0114 |
| grpo_complexity | llama4-scout | 0.070 [0.016, 0.125] | 0.0167 | 0.2171 |
| grpo_complexity | medgemma-27b | 0.054 [-0.012, 0.119] | 0.1302 | 0.6509 |
| grpo_complexity | medgemma-4b | 0.106 [0.039, 0.175] | 0.0046 | 0.0645 |
| grpo_complexity | medgemma1.5-4b | 0.180 [0.109, 0.251] | 0.0001 | 0.0027 |
| grpo_complexity | phi4-14b | 0.060 [0.004, 0.118] | 0.0470 | 0.4230 |
| grpo_complexity | qwen3-14b | 0.140 [0.070, 0.212] | 0.0003 | 0.0063 |
| grpo_complexity | qwen3-30b | 0.226 [0.144, 0.307] | 0.0001 | 0.0027 |

One sided 95% bound of Complexity minus GPT-OSS-120B: -0.057

## Supplementary Table 14. All of our models in one round

| Model | Pass rate | Gain over base | Share of points |
|---|---|---|---|
| base | 0.376 [0.306, 0.445] |  | 0.428 |
| grpo_complexity | 0.492 [0.425, 0.558] | 0.116 [0.057, 0.176] | 0.550 |
| grpo_complexity_again | 0.466 [0.397, 0.535] | 0.090 [0.026, 0.154] | 0.530 |
| grpo_hybrid | 0.522 [0.453, 0.590] | 0.146 [0.085, 0.208] | 0.553 |
| grpo_hybrid_again | 0.444 [0.374, 0.513] | 0.068 [0.004, 0.131] | 0.523 |
| grpo_rar_explicit | 0.478 [0.409, 0.545] | 0.102 [0.037, 0.168] | 0.537 |
| grpo_rar_implicit | 0.490 [0.420, 0.558] | 0.114 [0.046, 0.183] | 0.553 |
| sft | 0.332 [0.268, 0.398] | -0.044 [-0.113, 0.026] | 0.442 |
| sft_without_traces | 0.292 [0.229, 0.358] | -0.084 [-0.155, -0.015] | 0.407 |

SFT with minus without traces: 0.040 [-0.018, 0.097]

## Negative criteria met, December round

| Model | Share |
|---|---|
| base | 0.202 |
| grpo_complexity | 0.244 |
| grpo_complexity_again | 0.255 |
| grpo_hybrid | 0.259 |
| grpo_hybrid_again | 0.252 |
| grpo_rar_explicit | 0.235 |
| grpo_rar_implicit | 0.246 |
| sft | 0.224 |
| sft_without_traces | 0.235 |

## Supplementary Table 15. All 408 heart prompts

| Model | Pass rate | Gain over base | Share of points | After negative points |
|---|---|---|---|---|
| base | 0.340 |  | 0.394 | 0.296 |
| grpo_complexity | 0.490 | 0.149 [0.105, 0.193] | 0.519 | 0.407 |
| grpo_complexity_again | 0.424 | 0.083 [0.042, 0.125] | 0.487 | 0.380 |
| grpo_hybrid | 0.450 | 0.110 [0.065, 0.155] | 0.505 | 0.388 |
| grpo_hybrid_again | 0.413 | 0.073 [0.027, 0.118] | 0.476 | 0.361 |
| grpo_rar_explicit | 0.441 | 0.101 [0.055, 0.146] | 0.494 | 0.383 |
| grpo_rar_implicit | 0.438 | 0.097 [0.051, 0.144] | 0.504 | 0.396 |
| sft | 0.298 | -0.043 [-0.088, 0.003] | 0.392 | 0.288 |

Hybrid (again) minus RaR-Implicit, share of points: -0.028 [-0.048, -0.009] | after negative points: -0.035 [-0.056, -0.015]

## Supplementary Table 16. Reward settings, 408 prompts

| Model | Pass rate | Reference | Minus reference | Minus base |
|---|---|---|---|---|
| grpo_complexity_alpha1 | 0.436 | grpo_complexity_again | 0.012 [-0.030, 0.056] | 0.096 [0.051, 0.140] |
| grpo_complexity_alpha2 | 0.417 | grpo_complexity_again | -0.007 [-0.049, 0.035] | 0.076 [0.031, 0.121] |
| grpo_complexity_lambda0 | 0.461 | grpo_complexity_again | 0.037 [-0.006, 0.081] | 0.120 [0.072, 0.167] |
| grpo_hybrid_without_bonus | 0.446 | grpo_hybrid_again | 0.033 [-0.014, 0.079] | 0.106 [0.058, 0.152] |

hybrid: answers that met all criteria 0.0152

complexity: answers that met all criteria 0.0292

rar_explicit: 650 stored groups, equal pairs 0.099

rar_implicit: 600 stored groups, equal pairs 0.329

## Supplementary Table 17. Same 12,000 training answers, other reward settings

| Reward | Setting | Mean | SD | Zero | Equal pairs | Groups without signal | Correlation of advantages |
|---|---|---|---|---|---|---|---|
| hybrid | published | 5.09 | 4.57 | 0.239 | 0.147 | 0.013 | 1.000 |
| hybrid | {'bonus': 0} | 5.02 | 4.36 | 0.239 | 0.147 | 0.013 | 0.998 |
| hybrid | {'bonus': 10} | 5.17 | 4.85 | 0.239 | 0.147 | 0.013 | 0.999 |
| hybrid | {'pen': 0} | 6.71 | 5.32 | 0.168 | 0.134 | 0.007 | 0.890 |
| hybrid | {'pen': 7.5} | 4.20 | 4.29 | 0.296 | 0.183 | 0.019 | 0.946 |
| hybrid | {'pen': 15} | 2.79 | 4.32 | 0.548 | 0.379 | 0.123 | 0.642 |
| complexity | published | 7.28 | 6.44 | 0.190 | 0.187 | 0.028 | 1.000 |
| complexity | {'a': 1} | 8.23 | 6.60 | 0.190 | 0.187 | 0.028 | 0.999 |
| complexity | {'a': 2} | 4.85 | 5.93 | 0.190 | 0.187 | 0.028 | 0.988 |
| complexity | {'b': 0} | 6.35 | 5.62 | 0.190 | 0.187 | 0.028 | 1.000 |
| complexity | {'l': 0} | 12.28 | 7.91 | 0.066 | 0.180 | 0.021 | 0.683 |
| complexity | {'l': 0.25} | 9.53 | 6.85 | 0.114 | 0.150 | 0.015 | 0.922 |
| complexity | {'l': 1} | 4.68 | 6.84 | 0.518 | 0.399 | 0.174 | 0.781 |

## Supplementary Table 18. Training stability

| Run | Steps | Reward, first 300 | Reward, last 300 | Groups without signal | Median KL | Steps with KL over 10 | Median gradient norm |
|---|---|---|---|---|---|---|---|
| grpo_hybrid_again | 1000 | 4.14 | 4.63 | 0.022 | 0.0022 | 8 | 0.15 |
| grpo_hybrid_without_bonus | 1000 | 4.11 | 5.07 | 0.012 | 0.0035 | 2 | 0.14 |
| grpo_complexity_again | 1000 | 4.38 | 5.31 | 0.024 | 0.0027 | 3 | 0.14 |
| grpo_complexity_alpha1 | 1000 | 5.12 | 6.38 | 0.026 | 0.0036 | 4 | 0.15 |
| grpo_complexity_alpha2 | 1000 | 2.77 | 3.40 | 0.021 | 0.0026 | 3 | 0.14 |
| grpo_complexity_lambda0 | 1000 | 7.63 | 8.55 | 0.016 | 0.0025 | 4 | 0.15 |
| grpo_rar_explicit | 1000 | 5.11 | 6.94 | 0.003 | 0.0037 | 3 | 0.14 |
| grpo_rar_implicit | 1000 | 0.16 | 2.40 | 0.077 | 0.0044 | 6 | 0.14 |

## Supplementary Table 19. Pass rates with different judges

| Judge | Base | SFT | Hybrid | Complexity |
|---|---|---|---|---|
| GPT-OSS-120B, 500 rows | 0.376 | 0.332 | 0.522 | 0.492 |
| Qwen3.8-27B, 500 rows | 0.324 |  | 0.428 | 0.454 |
| GPT-OSS-120B on our own server, 500 rows |  | 0.306 |  | 0.464 |
| GPT-OSS-120B, 408 prompts | 0.336 | 0.287 | 0.446 | 0.478 |
| muse_glimmer_1.5_low_effort, 408 prompts | 0.414 | 0.515 | 0.525 | 0.605 |
| muse_glimmer_1.5_high_effort, 408 prompts | 0.203 | 0.159 | 0.287 | 0.333 |

## Differences with the other judges

| Judge | Hybrid minus base | Complexity minus base | Hybrid minus SFT | Complexity minus SFT |
|---|---|---|---|---|
| Qwen3.8-27B | 0.104 [0.042, 0.168] | 0.130 [0.069, 0.192] |  |  |
| GPT-OSS-120B on our own server |  |  |  | 0.158 [0.101, 0.218] |
| muse_glimmer_1.5_low_effort | 0.110 [0.056, 0.164] | 0.191 [0.135, 0.248] | 0.010 [-0.047, 0.066] | 0.091 [0.034, 0.147] |
| muse_glimmer_1.5_high_effort | 0.083 [0.037, 0.130] | 0.130 [0.088, 0.174] | 0.127 [0.086, 0.169] | 0.174 [0.130, 0.218] |

Same verdict on a criterion, Complexity answers: hosted and own server 0.868, two hosted rounds 0.878, GPT-OSS-120B and Qwen3.8-27B 0.821

## Agreement with the physicians of HealthBench

| Judge | Rows | Agreement | Kappa |
|---|---|---|---|
| gpt_oss_120b | 3182 | 0.701 | 0.257 |
| muse_glimmer_1.5_low_effort | 3182 | 0.729 | 0.322 |
| muse_glimmer_1.5_high_effort | 3182 | 0.707 | 0.341 |
| two physicians | 3182 | 0.751 | 0.365 |

Same 1,044 test answers, pairs with the same Hybrid reward: 0.233

Same 1,044 test answers, pairs with the same Complexity reward: 0.266

Same 1,044 test answers, pairs with the same RaR-Implicit reward: 0.448

## Supplementary Table 21. Multiple choice questions (1131)

| Model | MedMCQA | MedQA | Both | Minus base |
|---|---|---|---|---|
| base | 0.759 | 0.635 | 0.738 [0.713, 0.764] |  |
| sft | 0.741 | 0.625 | 0.721 [0.696, 0.747] | -0.017 [-0.044, 0.011] |
| grpo_rar_explicit | 0.740 | 0.677 | 0.729 [0.703, 0.755] | -0.009 [-0.034, 0.017] |
| grpo_rar_implicit | 0.773 | 0.646 | 0.752 [0.726, 0.776] | 0.013 [-0.010, 0.035] |
| grpo_complexity | 0.784 | 0.682 | 0.767 [0.742, 0.791] | 0.028 [0.006, 0.050] |
| grpo_hybrid | 0.735 | 0.656 | 0.721 [0.696, 0.747] | -0.017 [-0.042, 0.008] |

## Supplementary Table 22. Longer output limit, 174 prompts

| Model | 1,024 tokens | 3,072 tokens | Minus base at 3,072 | Minus SFT at 3,072 |
|---|---|---|---|---|
| base | 0.379 | 0.391 |  |  |
| sft | 0.310 | 0.391 | 0.000 [-0.080, 0.080] |  |
| grpo_hybrid | 0.500 | 0.489 | 0.098 [0.029, 0.167] | 0.098 [0.029, 0.167] |
| grpo_complexity | 0.471 | 0.494 | 0.103 [0.029, 0.178] | 0.103 [0.023, 0.178] |
| grpo_rar_implicit | 0.477 | 0.529 | 0.138 [0.069, 0.213] | 0.138 [0.063, 0.213] |
| gpt-oss-120b | 0.511 | 0.747 | 0.356 [0.276, 0.437] | 0.356 [0.270, 0.443] |

GPT-OSS-120B minus Hybrid at 3,072: 0.259 [0.184, 0.333] | minus Complexity: 0.253 [0.178, 0.328]

## Supplementary Table 25. Other scoring rules, main round

| Rule | Base | Hybrid | Complexity | Hybrid minus base | Complexity minus base |
|---|---|---|---|---|---|
| main rule | 0.362 | 0.498 | 0.502 | 0.136 [0.080, 0.191] | 0.140 [0.082, 0.198] |
| negative points subtracted | 0.276 | 0.380 | 0.406 | 0.104 [0.052, 0.155] | 0.130 [0.076, 0.185] |
| rows answered by the base model (448) | 0.404 | 0.504 | 0.496 | 0.100 [0.046, 0.155] | 0.092 [0.039, 0.145] |
