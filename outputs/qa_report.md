# Evaluation Report – Chronological Split per Market

- Train rows: 9831; Valid rows: 285; n_valid_months: 1
- Train months: 35; Valid months: 1

## Metrics by Step
name, wMAPE, adjR2
baseline_ridge, 0.1185, 0.9920
+weights, 0.0998, 0.9941
+relprice_only, 0.1213, 0.9795
+relprice+trend, 150.0910, -345375.2055
+stack_ridge_lgbm, 0.6452, 0.9761

## Top 20 SKUs by Volume (validation)
sku_str, vol, wMAPE, mean_resid_sign, n
brand16 sub_brand3 BOTELLA RETORNABLE 330.0, 493187.81, 0.0076, -1.000, 1
brand12 sub_brand3 BOTELLA RETORNABLE 330.0, 270438.94, 0.0509, -1.000, 1
brand16 sub_brand5 BOTELLA RETORNABLE 330.0, 197018.58, 0.0541, 1.000, 1
brand12 sub_brand3 BOTELLA RETORNABLE 1000.0, 123725.08, 0.0998, 1.000, 1
brand16 sub_brand3 BOTELLA RETORNABLE 1000.0, 84680.06, 0.0111, -1.000, 1
brand3 sub_brand12 BOTELLA RETORNABLE 320.0, 75895.05, 0.0289, 1.000, 1
brand16 sub_brand3 LATA NO RETORNABLE 330.0, 75541.77, 0.0062, 1.000, 1
brand3 sub_brand3 BOTELLA RETORNABLE 330.0, 67876.81, 0.2782, 1.000, 1
brand12 sub_brand3 LATA NO RETORNABLE 330.0, 57134.95, 0.1382, 1.000, 1
brand1 sub_brand1 BOTELLA RETORNABLE 330.0, 54549.36, 0.1286, 1.000, 1
brand50 sub_brand9 BOTELLA NO RETORNABLE 210.0, 52755.98, 0.0513, 1.000, 1
brand16 sub_brand5 BOTELLA RETORNABLE 1000.0, 49781.35, 0.0917, 1.000, 1
brand3 sub_brand3 BOTELLA RETORNABLE 750.0, 44040.47, 0.0077, -1.000, 1
brand12 sub_brand3 BOTELLA RETORNABLE 750.0, 38758.46, 0.1014, -1.000, 1
brand71 sub_brand3 BOTELLA RETORNABLE 175.0, 34169.59, 0.0386, 1.000, 1
brand45 sub_brand2 LATA NO RETORNABLE 269.0, 33027.27, 0.2564, 1.000, 1
brand1 sub_brand1 LATA NO RETORNABLE 330.0, 30271.16, 0.2381, 1.000, 1
brand12 sub_brand3 LATA NO RETORNABLE 473.0, 29864.50, 0.1054, 1.000, 1
brand36 sub_brand3 LATA NO RETORNABLE 330.0, 28894.44, 0.2537, -1.000, 1
brand15 sub_brand3 BOTELLA RETORNABLE 330.0, 28706.60, 0.3118, 1.000, 1

## Volume-weighted Deciles (validation)
decile, vol, wMAPE
D10, 251507.73, 5.4614
D3, 493187.81, 0.0076
D4, 467457.52, 0.0522
D5, 208405.14, 0.0638
D6, 276448.58, 0.1065
D7, 239885.62, 0.0774
D8, 261351.62, 0.2072
D9, 244509.69, 0.2181