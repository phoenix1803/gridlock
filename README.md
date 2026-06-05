# Traffic Demand Prediction Challenge

This repository contains the complete execution pipeline for predicting urban traffic demand. The objective of this project is to provide highly accurate predictions of travel demand using spatial, temporal, and interaction features derived from transportation dynamics.

## Repository Structure

The primary contents of this directory are organized as follows:

*   **`dataset/`**: This directory contains the original data files provided for the challenge, including the primary `train.csv` and `test.csv` files used for modeling.
*   **`solution/`**: This directory contains the initial high-accuracy modeling pipeline. It implements rigorous feature engineering, including basic geohash aggregations and cyclical time parsing, paired with an optimized ensemble to establish a strong baseline performance.
*   **`solution_2/`**: This directory contains the final advanced modeling pipeline. It implements deep out-of-fold target encodings, hierarchical spatial profiles, domain-specific interaction features, and momentum features anchored to the most recent data. This directory utilizes a meta-learner stacking strategy to achieve the highest evaluation metrics.
*   **`catboost_info/`**: A standard directory generated automatically by the CatBoost regressor, containing training logs and execution metadata.

## Execution

For the final evaluation, navigate to the `solution_2` directory and consult the execution scripts and Jupyter notebooks provided within. The evaluated notebooks detail the exact data science stack, exploratory data analysis procedures, and ensembling strategies utilized to generate the finalized `submission.csv`.
