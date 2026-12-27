# MX-FlashAttn Phase 1 — Bit-Exact Accuracy & Bit-Width Summary

## 1. Outlier-Heavy Attention Stress Suite (SQNR in dB)

```text
benchmark                          stress:gaussian_clean  stress:heavy_tail_student_t  stress:llm_attention_sink  stress:multi_scale_channels
mode                                                                                                                                         
fp16                                               70.17                        65.00                      61.17                        59.18
fp32                                              108.96                       120.02                     145.43                       129.21
mx_flashattn_k16_cordic                            14.90                         9.85                      10.94                         6.44
mx_flashattn_k16_full                              14.88                         9.85                      11.35                         6.47
mx_flashattn_k16_fwht16_full                       15.07                        11.75                      14.63                         6.91
mx_flashattn_k16_fwht16_native_b2                  10.28                         8.24                      14.57                         7.34
mx_flashattn_k16_fwht64_full                       14.94                        11.41                      12.83                         7.79
mx_flashattn_k32_full                              15.10                         9.72                      11.47                         6.44
mxfp4_k16_exact_sm                                 14.92                         9.88                      11.32                         6.37
mxfp4_k16_q84_csd5                                 14.82                         9.87                      11.28                         6.37
mxfp4_k16_q84_csd6                                 14.89                         9.88                      11.29                         6.37
mxfp4_k16_q86_csd5                                 14.80                         9.86                      11.28                         6.37
mxfp4_k16_q86_csd6                                 14.91                         9.87                      11.29                         6.37
mxfp4_k32_exact_sm                                 15.12                         9.75                      11.39                         6.36
mxint5_k16_exact_sm                                21.21                        15.59                      16.69                        11.27
mxint5_k16_full                                    21.14                        15.60                      16.52                        11.20
mxint5_k16_fwht64_full                             21.13                        17.79                      21.04                        14.17
static_int4                                        12.06                         4.15                       5.30                         3.70
static_int8                                        37.21                        28.78                      23.28                        25.82
```

## 2. Base-2 Online Softmax Bit-Width Lock-Down (Isolated SQNR dB vs Exact exp())

```text
csd_bits       4      5      6      7
score_fmt                            
Q14.4      29.98  30.36  38.03  38.23
Q14.5      30.44  30.82  41.05  41.56
Q14.6      30.43  30.79  41.96  42.61
```

## 3. End-to-End Transformer Workloads (Top-1 Accuracy %)

```text
benchmark                          audio_kws_speechcommands  jet_transformer_S32  tiny_vit_cifar10
mode                                                                                              
fp16                                                  45.88                79.00             59.10
fp32                                                  45.88                79.00             59.10
mx_flashattn_k16_cordic                               46.13                78.33             58.80
mx_flashattn_k16_full                                 45.88                78.33             58.80
mx_flashattn_k16_fwht16_full                          45.88                79.17             58.85
mx_flashattn_k16_fwht16_native_b2                     46.63                71.67             57.45
mx_flashattn_k16_fwht64_full                          46.13                79.17             59.70
mx_flashattn_k32_full                                 45.88                78.17             59.10
mxfp4_k16_exact_sm                                    46.13                78.33             59.35
mxfp4_k16_q84_csd5                                    46.25                78.83             59.50
mxfp4_k16_q84_csd6                                    46.13                78.50             59.35
mxfp4_k16_q86_csd5                                    46.00                78.83             59.45
mxfp4_k16_q86_csd6                                    46.00                78.33             59.45
mxfp4_k32_exact_sm                                    46.13                78.67             59.20
mxint5_k16_exact_sm                                   45.63                79.67             59.05
mxint5_k16_full                                       46.00                78.67             58.80
mxint5_k16_fwht64_full                                46.25                78.33             59.05
static_int4                                           45.50                79.00             59.20
static_int8                                           45.88                79.17             59.05
```

## 4. Real Pretrained LLM Layers (GPT-2 / TinyLlama)

```text
                   benchmark                              mode  attn_sqnr_db  attn_cosine  norm_sqnr_db      ppl  skip_rate
                     gpt2_L0                              fp32      103.7300       1.0000      119.9997 120.3927     0.0000
                     gpt2_L0                              fp16       73.8166       1.0000      119.9997 120.4018     0.0000
                     gpt2_L0                       static_int8       37.9770       0.9999      119.9997 119.9124     0.0000
                     gpt2_L0                       static_int4       12.6854       0.9738      119.9997 139.3694     0.0000
                     gpt2_L0                mxfp4_k32_exact_sm       17.9196       0.9923      119.9997 130.6942     0.0000
                     gpt2_L0                mxfp4_k16_exact_sm       17.8577       0.9924      119.9997 124.7545     0.0000
                     gpt2_L0               mxint5_k16_exact_sm       23.9222       0.9980      119.9997 121.3336     0.0000
                     gpt2_L0                mxfp4_k16_q84_csd5       17.7841       0.9923      119.9997 128.5125     0.0187
                     gpt2_L0                mxfp4_k16_q84_csd6       17.8326       0.9924      119.9997 124.5650     0.0187
                     gpt2_L0                mxfp4_k16_q86_csd5       17.7660       0.9922      119.9997 127.1843     0.0187
                     gpt2_L0                mxfp4_k16_q86_csd6       17.8517       0.9924      119.9997 124.0843     0.0187
                     gpt2_L0             mx_flashattn_k32_full       17.9146       0.9923       28.6306 133.9311     0.0200
                     gpt2_L0             mx_flashattn_k16_full       17.8517       0.9924       28.6306 124.0843     0.0187
                     gpt2_L0           mx_flashattn_k16_cordic       17.8517       0.9924       28.6306 124.0843     0.0187
                     gpt2_L0                   mxint5_k16_full       23.8972       0.9980       28.6306 120.4364     0.0230
                     gpt2_L0      mx_flashattn_k16_fwht16_full       18.1446       0.9926       28.6306 119.9338     0.0178
                     gpt2_L0      mx_flashattn_k16_fwht64_full       18.4070       0.9930       28.6306 124.1179     0.0188
                     gpt2_L0            mxint5_k16_fwht64_full       24.8202       0.9984       28.6306 119.6839     0.0228
                     gpt2_L0 mx_flashattn_k16_fwht16_native_b2       13.8466       0.9824       28.6306 134.5703     0.0016
                     gpt2_L5                              fp32      107.9369       1.0000      120.0000 120.3927     0.0000
                     gpt2_L5                              fp16       66.3067       1.0000      120.0000 120.4018     0.0000
                     gpt2_L5                       static_int8       29.6500       0.9995      120.0000 119.9124     0.0000
                     gpt2_L5                       static_int4        5.1678       0.8900      120.0000 139.3694     0.0000
                     gpt2_L5                mxfp4_k32_exact_sm       10.9715       0.9601      120.0000 130.6942     0.0000
                     gpt2_L5                mxfp4_k16_exact_sm       10.9834       0.9599      120.0000 124.7545     0.0000
                     gpt2_L5               mxint5_k16_exact_sm       17.4476       0.9910      120.0000 121.3336     0.0000
                     gpt2_L5                mxfp4_k16_q84_csd5       10.9727       0.9598      120.0000 128.5125     0.1127
                     gpt2_L5                mxfp4_k16_q84_csd6       10.9752       0.9598      120.0000 124.5650     0.1127
                     gpt2_L5                mxfp4_k16_q86_csd5       10.9669       0.9597      120.0000 127.1843     0.1121
                     gpt2_L5                mxfp4_k16_q86_csd6       10.9697       0.9597      120.0000 124.0843     0.1121
                     gpt2_L5             mx_flashattn_k32_full       10.9664       0.9601       21.5909 133.9311     0.1161
                     gpt2_L5             mx_flashattn_k16_full       10.9697       0.9597       21.5909 124.0843     0.1121
                     gpt2_L5           mx_flashattn_k16_cordic       10.9697       0.9597       21.5909 124.0843     0.1121
                     gpt2_L5                   mxint5_k16_full       17.4426       0.9910       21.5909 120.4364     0.1304
                     gpt2_L5      mx_flashattn_k16_fwht16_full       13.2308       0.9760       21.5909 119.9338     0.1146
                     gpt2_L5      mx_flashattn_k16_fwht64_full       13.0745       0.9753       21.5909 124.1179     0.1139
                     gpt2_L5            mxint5_k16_fwht64_full       19.8858       0.9950       21.5909 119.6839     0.1300
                     gpt2_L5 mx_flashattn_k16_fwht16_native_b2        6.7511       0.8992       21.5909 134.5703     0.0215
                    gpt2_L11                              fp32      113.8421       1.0000      120.0000 120.3927     0.0000
                    gpt2_L11                              fp16       72.9681       1.0000      120.0000 120.4018     0.0000
                    gpt2_L11                       static_int8       34.0617       0.9998      120.0000 119.9124     0.0000
                    gpt2_L11                       static_int4       12.1975       0.9707      120.0000 139.3694     0.0000
                    gpt2_L11                mxfp4_k32_exact_sm       18.2035       0.9924      120.0000 130.6942     0.0000
                    gpt2_L11                mxfp4_k16_exact_sm       18.1506       0.9923      120.0000 124.7545     0.0000
                    gpt2_L11               mxint5_k16_exact_sm       25.0742       0.9985      120.0000 121.3336     0.0000
                    gpt2_L11                mxfp4_k16_q84_csd5       18.0848       0.9922      120.0000 128.5125     0.0001
                    gpt2_L11                mxfp4_k16_q84_csd6       18.1293       0.9923      120.0000 124.5650     0.0001
                    gpt2_L11                mxfp4_k16_q86_csd5       18.0734       0.9922      120.0000 127.1843     0.0001
                    gpt2_L11                mxfp4_k16_q86_csd6       18.1320       0.9923      120.0000 124.0843     0.0001
                    gpt2_L11             mx_flashattn_k32_full       18.1784       0.9924       22.6809 133.9311     0.0001
                    gpt2_L11             mx_flashattn_k16_full       18.1320       0.9923       22.6809 124.0843     0.0001
                    gpt2_L11           mx_flashattn_k16_cordic       18.1320       0.9923       22.6809 124.0843     0.0001
                    gpt2_L11                   mxint5_k16_full       24.9764       0.9984       22.6809 120.4364     0.0005
                    gpt2_L11      mx_flashattn_k16_fwht16_full       18.7636       0.9934       22.6809 119.9338     0.0002
                    gpt2_L11      mx_flashattn_k16_fwht64_full       18.2522       0.9925       22.6809 124.1179     0.0003
                    gpt2_L11            mxint5_k16_fwht64_full       25.2668       0.9985       22.6809 119.6839     0.0005
                    gpt2_L11 mx_flashattn_k16_fwht16_native_b2       11.0113       0.9636       22.6809 134.5703     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                              fp32       73.8740       1.0000       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                              fp16       71.3915       1.0000       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                       static_int8       32.0178       0.9997       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                       static_int4        8.0598       0.9249       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                mxfp4_k32_exact_sm       15.2030       0.9850       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                mxfp4_k16_exact_sm       15.8872       0.9874       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0               mxint5_k16_exact_sm       19.2222       0.9940       98.9942      NaN     0.0000
 TinyLlama-1.1B-Chat-v1.0_L0                mxfp4_k16_q84_csd5       15.8208       0.9872       98.9942      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0                mxfp4_k16_q84_csd6       15.8669       0.9873       98.9942      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0                mxfp4_k16_q86_csd5       15.8395       0.9873       98.9942      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0                mxfp4_k16_q86_csd6       15.8799       0.9874       98.9942      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0             mx_flashattn_k32_full       15.0084       0.9843       23.5391      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0             mx_flashattn_k16_full       15.6184       0.9866       23.5391      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0           mx_flashattn_k16_cordic       15.1213       0.9849       23.5391      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0                   mxint5_k16_full       18.9678       0.9937       23.5391      NaN     0.0003
 TinyLlama-1.1B-Chat-v1.0_L0      mx_flashattn_k16_fwht16_full       14.7855       0.9835       23.5391      NaN     0.0001
 TinyLlama-1.1B-Chat-v1.0_L0      mx_flashattn_k16_fwht64_full       16.0476       0.9880       23.5391      NaN     0.0001
 TinyLlama-1.1B-Chat-v1.0_L0            mxint5_k16_fwht64_full       22.4992       0.9972       23.5391      NaN     0.0002
 TinyLlama-1.1B-Chat-v1.0_L0 mx_flashattn_k16_fwht16_native_b2       10.3975       0.9582       23.5391      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                              fp32       92.0533       1.0000      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                              fp16       63.6168       1.0000      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                       static_int8       23.8261       0.9979      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                       static_int4        2.2832       0.7902      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                mxfp4_k32_exact_sm        7.1176       0.9272      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                mxfp4_k16_exact_sm        7.5016       0.9293      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10               mxint5_k16_exact_sm       14.7525       0.9842      112.0103      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L10                mxfp4_k16_q84_csd5        7.4741       0.9289      112.0103      NaN     0.0164
TinyLlama-1.1B-Chat-v1.0_L10                mxfp4_k16_q84_csd6        7.4898       0.9291      112.0103      NaN     0.0164
TinyLlama-1.1B-Chat-v1.0_L10                mxfp4_k16_q86_csd5        7.4888       0.9292      112.0103      NaN     0.0161
TinyLlama-1.1B-Chat-v1.0_L10                mxfp4_k16_q86_csd6        7.4953       0.9292      112.0103      NaN     0.0161
TinyLlama-1.1B-Chat-v1.0_L10             mx_flashattn_k32_full        7.3928       0.9301       21.4335      NaN     0.0197
TinyLlama-1.1B-Chat-v1.0_L10             mx_flashattn_k16_full        7.8584       0.9323       21.4335      NaN     0.0167
TinyLlama-1.1B-Chat-v1.0_L10           mx_flashattn_k16_cordic        7.5499       0.9184       21.4335      NaN     0.0201
TinyLlama-1.1B-Chat-v1.0_L10                   mxint5_k16_full       14.5166       0.9828       21.4335      NaN     0.0307
TinyLlama-1.1B-Chat-v1.0_L10      mx_flashattn_k16_fwht16_full        9.2726       0.9451       21.4335      NaN     0.0175
TinyLlama-1.1B-Chat-v1.0_L10      mx_flashattn_k16_fwht64_full        9.2368       0.9416       21.4335      NaN     0.0256
TinyLlama-1.1B-Chat-v1.0_L10            mxint5_k16_fwht64_full       15.8518       0.9870       21.4335      NaN     0.0312
TinyLlama-1.1B-Chat-v1.0_L10 mx_flashattn_k16_fwht16_native_b2        2.7269       0.8121       21.4335      NaN     0.0001
TinyLlama-1.1B-Chat-v1.0_L21                              fp32      103.9998       1.0000      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21                              fp16       67.1681       1.0000      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21                       static_int8       27.3220       0.9991      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21                       static_int4        4.5377       0.8786      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21                mxfp4_k32_exact_sm       10.9172       0.9642      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21                mxfp4_k16_exact_sm       11.5037       0.9664      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21               mxint5_k16_exact_sm       16.5741       0.9893      113.8361      NaN     0.0000
TinyLlama-1.1B-Chat-v1.0_L21                mxfp4_k16_q84_csd5       11.4777       0.9662      113.8361      NaN     0.0053
TinyLlama-1.1B-Chat-v1.0_L21                mxfp4_k16_q84_csd6       11.4922       0.9663      113.8361      NaN     0.0053
TinyLlama-1.1B-Chat-v1.0_L21                mxfp4_k16_q86_csd5       11.4710       0.9662      113.8361      NaN     0.0052
TinyLlama-1.1B-Chat-v1.0_L21                mxfp4_k16_q86_csd6       11.5003       0.9664      113.8361      NaN     0.0052
TinyLlama-1.1B-Chat-v1.0_L21             mx_flashattn_k32_full       10.9488       0.9648       20.5733      NaN     0.0056
TinyLlama-1.1B-Chat-v1.0_L21             mx_flashattn_k16_full       11.5500       0.9670       20.5733      NaN     0.0053
TinyLlama-1.1B-Chat-v1.0_L21           mx_flashattn_k16_cordic       11.6433       0.9677       20.5733      NaN     0.0063
TinyLlama-1.1B-Chat-v1.0_L21                   mxint5_k16_full       16.5903       0.9894       20.5733      NaN     0.0090
TinyLlama-1.1B-Chat-v1.0_L21      mx_flashattn_k16_fwht16_full       13.0659       0.9754       20.5733      NaN     0.0047
TinyLlama-1.1B-Chat-v1.0_L21      mx_flashattn_k16_fwht64_full       12.7688       0.9733       20.5733      NaN     0.0056
TinyLlama-1.1B-Chat-v1.0_L21            mxint5_k16_fwht64_full       19.1187       0.9939       20.5733      NaN     0.0087
TinyLlama-1.1B-Chat-v1.0_L21 mx_flashattn_k16_fwht16_native_b2        6.5619       0.8943       20.5733      NaN     0.0000
```
