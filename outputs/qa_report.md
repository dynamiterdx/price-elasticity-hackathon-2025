# Round 1 – Price Elasticity QA Report

## Data Coverage
- Train rows: 12982
- Unique SKUs: 408
- Date span (monthly): 2021-11 to 2024-10

## Basic Accuracy
- Validation not computed (insufficient time coverage)

## Elasticity Sanity Checks
- Own elasticity count: 349
- Own elasticity range: [-3.659, -0.100] (bounds: [-5.0, -0.1])
- Cross elasticity sample range: [0.010, 0.013] (bounds: [0.01, 2.0])
- Signs enforced: own < 0, cross > 0
- Coverage: one own per SKU present in training; cross per provided template

## Imputations/Capping
- Logs use eps=1e-6; log1p for distribution/inventory to handle zeros
- Predictions floor at 0.0 (no negative volumes)
- Elasticities clipped to specified bounds