# Nfl-Fourth-Down-Analysis

## Overview
Analyzed 1.5M+ NFL play-by-play records (1999-2024) using Apache Spark (PySpark) to classify fourth-down decisions (GO, PUNT, FIELD GOAL).

## Technologies
- PySpark, Apache Spark
- Python
- Penn State ICDS HPC Cluster (Linux SSH)
- Parquet storage optimization

## Key Findings
- 94,709 valid fourth-down plays analyzed
- Logistic regression achieved 87% accuracy
- Only 26% recall for GO decisions due to class imbalance
- Dan Campbell/Lions aggressive strategy validated

## Features Engineered
- Distance bucket, field position bucket, score bucket
- Win probability, EPA, WPA
