# MX-FlashAttn SW-HW Co-Design Summary

## 1. Zero-DSP FWHT-16 / FWHT-64 Outlier Smoothing (SQNR dB)

```text
benchmark                     stress:gaussian_clean  stress:heavy_tail_student_t  stress:llm_attention_sink  stress:multi_scale_channels
mode                                                                                                                                    
fp32                                         108.96                       120.02                     145.43                       129.21
mx_flashattn_k16_full                         14.88                         9.85                      11.35                         6.47
mx_flashattn_k16_fwht16_full                  15.07                        11.75                      14.63                         6.91
mx_flashattn_k16_fwht64_full                  14.94                        11.41                      12.83                         7.79
mxfp4_k32_exact_sm                            15.12                         9.75                      11.39                         6.36
mxint5_k16_full                               21.14                        15.60                      16.52                        11.20
mxint5_k16_fwht64_full                        21.13                        17.79                      21.04                        14.17
static_int4                                   12.06                         4.15                       5.30                         3.70
```

## 2. FWHT-16 / FWHT-64 on Real GPT-2 & TinyLlama-1.1B

```text
                   benchmark                         mode  attn_sqnr_db  attn_cosine     ppl
                     gpt2_L0                         fp32       103.730        1.000 120.393
                     gpt2_L0                  static_int4        12.685        0.974 139.369
                     gpt2_L0           mxfp4_k32_exact_sm        17.920        0.992 130.694
                     gpt2_L0        mx_flashattn_k16_full        17.852        0.992 124.084
                     gpt2_L0 mx_flashattn_k16_fwht16_full        18.145        0.993 119.934
                     gpt2_L0 mx_flashattn_k16_fwht64_full        18.407        0.993 124.118
                     gpt2_L0              mxint5_k16_full        23.897        0.998 120.436
                     gpt2_L0       mxint5_k16_fwht64_full        24.820        0.998 119.684
                     gpt2_L5                         fp32       107.937        1.000 120.393
                     gpt2_L5                  static_int4         5.168        0.890 139.369
                     gpt2_L5           mxfp4_k32_exact_sm        10.972        0.960 130.694
                     gpt2_L5        mx_flashattn_k16_full        10.970        0.960 124.084
                     gpt2_L5 mx_flashattn_k16_fwht16_full        13.231        0.976 119.934
                     gpt2_L5 mx_flashattn_k16_fwht64_full        13.075        0.975 124.118
                     gpt2_L5              mxint5_k16_full        17.443        0.991 120.436
                     gpt2_L5       mxint5_k16_fwht64_full        19.886        0.995 119.684
                    gpt2_L11                         fp32       113.842        1.000 120.393
                    gpt2_L11                  static_int4        12.198        0.971 139.369
                    gpt2_L11           mxfp4_k32_exact_sm        18.203        0.992 130.694
                    gpt2_L11        mx_flashattn_k16_full        18.132        0.992 124.084
                    gpt2_L11 mx_flashattn_k16_fwht16_full        18.764        0.993 119.934
                    gpt2_L11 mx_flashattn_k16_fwht64_full        18.252        0.993 124.118
                    gpt2_L11              mxint5_k16_full        24.976        0.998 120.436
                    gpt2_L11       mxint5_k16_fwht64_full        25.267        0.999 119.684
 TinyLlama-1.1B-Chat-v1.0_L0                         fp32        73.874        1.000     NaN
 TinyLlama-1.1B-Chat-v1.0_L0                  static_int4         8.060        0.925     NaN
 TinyLlama-1.1B-Chat-v1.0_L0           mxfp4_k32_exact_sm        15.203        0.985     NaN
 TinyLlama-1.1B-Chat-v1.0_L0        mx_flashattn_k16_full        15.618        0.987     NaN
 TinyLlama-1.1B-Chat-v1.0_L0 mx_flashattn_k16_fwht16_full        14.785        0.984     NaN
 TinyLlama-1.1B-Chat-v1.0_L0 mx_flashattn_k16_fwht64_full        16.048        0.988     NaN
 TinyLlama-1.1B-Chat-v1.0_L0              mxint5_k16_full        18.968        0.994     NaN
 TinyLlama-1.1B-Chat-v1.0_L0       mxint5_k16_fwht64_full        22.499        0.997     NaN
TinyLlama-1.1B-Chat-v1.0_L10                         fp32        92.053        1.000     NaN
TinyLlama-1.1B-Chat-v1.0_L10                  static_int4         2.283        0.790     NaN
TinyLlama-1.1B-Chat-v1.0_L10           mxfp4_k32_exact_sm         7.118        0.927     NaN
TinyLlama-1.1B-Chat-v1.0_L10        mx_flashattn_k16_full         7.858        0.932     NaN
TinyLlama-1.1B-Chat-v1.0_L10 mx_flashattn_k16_fwht16_full         9.273        0.945     NaN
TinyLlama-1.1B-Chat-v1.0_L10 mx_flashattn_k16_fwht64_full         9.237        0.942     NaN
TinyLlama-1.1B-Chat-v1.0_L10              mxint5_k16_full        14.517        0.983     NaN
TinyLlama-1.1B-Chat-v1.0_L10       mxint5_k16_fwht64_full        15.852        0.987     NaN
TinyLlama-1.1B-Chat-v1.0_L21                         fp32       104.000        1.000     NaN
TinyLlama-1.1B-Chat-v1.0_L21                  static_int4         4.538        0.879     NaN
TinyLlama-1.1B-Chat-v1.0_L21           mxfp4_k32_exact_sm        10.917        0.964     NaN
TinyLlama-1.1B-Chat-v1.0_L21        mx_flashattn_k16_full        11.550        0.967     NaN
TinyLlama-1.1B-Chat-v1.0_L21 mx_flashattn_k16_fwht16_full        13.066        0.975     NaN
TinyLlama-1.1B-Chat-v1.0_L21 mx_flashattn_k16_fwht64_full        12.769        0.973     NaN
TinyLlama-1.1B-Chat-v1.0_L21              mxint5_k16_full        16.590        0.989     NaN
TinyLlama-1.1B-Chat-v1.0_L21       mxint5_k16_fwht64_full        19.119        0.994     NaN
```

## 3. Dual-Mode Adaptive Mixed-Precision Pareto (MXFP4 + MXINT5)

```text
       variant  fwht  mxint5_fraction  avg_bits_per_elem  bram_vs_fp16           promoted_layers  gpt2_ppl  delta_ppl
 fp32_baseline     0            0.000             32.000         2.000                      none   120.393      0.000
hybrid_no_fwht     0            0.000              4.500         0.281                      none   124.084      3.692
hybrid_no_fwht     0            0.167              4.667         0.292                       4,5   124.827      4.434
hybrid_no_fwht     0            0.250              4.750         0.297                     4,5,6   124.600      4.207
hybrid_no_fwht     0            0.500              5.000         0.312               4,5,6,7,8,9   126.272      5.879
hybrid_no_fwht     0            1.000              5.500         0.344 0,1,2,3,4,5,6,7,8,9,10,11   120.436      0.044
 hybrid_fwht64    64            0.000              4.500         0.281                      none   124.118      3.725
 hybrid_fwht64    64            0.167              4.667         0.292                       4,5   120.963      0.571
 hybrid_fwht64    64            0.250              4.750         0.297                     4,5,6   120.593      0.200
 hybrid_fwht64    64            0.500              5.000         0.312               4,5,6,7,8,9   121.830      1.438
 hybrid_fwht64    64            1.000              5.500         0.344 0,1,2,3,4,5,6,7,8,9,10,11   119.684     -0.709
```

## 4. Hardware-in-the-Loop STE QAT & Native Base-2 Softmax

```text
               task                       stage  top1_acc_pct  delta_vs_fp32
jet_transformer_S32               FP32_baseline         72.83           0.00
jet_transformer_S32               PTQ_mxfp4_k16         71.33          -1.50
jet_transformer_S32        PTQ_mxfp4_k16_fwht16         72.17          -0.67
jet_transformer_S32    STE_QAT_mxfp4_k16_fwht16         76.17           3.33
jet_transformer_S32 STE_QAT_native_base2_fwht16         78.50           5.67
   tiny_vit_cifar10               FP32_baseline         59.65           0.00
   tiny_vit_cifar10               PTQ_mxfp4_k16         59.25          -0.40
   tiny_vit_cifar10        PTQ_mxfp4_k16_fwht16         59.70           0.05
   tiny_vit_cifar10    STE_QAT_mxfp4_k16_fwht16         57.90          -1.75
   tiny_vit_cifar10 STE_QAT_native_base2_fwht16         59.15          -0.50
```
