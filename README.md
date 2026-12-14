# Detecting Anomalous Activity in a Ship's Engine

Unsupervised anomaly detection on ship engine sensor data, comparing a statistical method (IQR) with two machine learning models (One-Class SVM and Isolation Forest) to flag engines that may need maintenance before they fail.

**Tools:** Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter

## Business problem

A poorly maintained ship engine can cause breakdowns, safety hazards, higher fuel consumption and delayed deliveries. The aim of this project is to build an anomaly detection approach that flags unusual engine behaviour early, so a shipping company can plan timely maintenance, reduce downtime and keep its crew safe.

Anomalies are expected to be rare, around **1% to 5%** of readings, so each method was tuned to flag a share of the data within that range.

## Data

19,535 engine readings with six continuously monitored features and no missing or duplicate values:

| Feature | What it measures |
|---|---|
| Engine rpm | Engine speed (revolutions per minute) |
| Lub oil pressure | Lubrication oil pressure |
| Fuel pressure | Fuel pressure |
| Coolant pressure | Coolant system pressure |
| lub oil temp | Lubrication oil temperature |
| Coolant temp | Coolant temperature |

Source: Devabrat, M. (2022). *Predictive Maintenance on Ship's Main Engine using AI*. IEEE Dataport. https://dx.doi.org/10.21227/g3za-v415. The notebook loads the data directly from a URL, so no download is needed.

## Approach

1. **Exploratory data analysis:** data quality checks, descriptive statistics, histograms and box plots. Most features are right-skewed and not normally distributed, so non-parametric methods were preferred.
2. **Statistical method, Interquartile Range (IQR):** flag each value outside 1.5 × IQR, then label a reading as anomalous when two or more features are outliers at the same time.
3. **One-Class SVM:** features standardised, then a grid of `gamma` and `nu` values tested to find settings that flag 1% to 5% of readings.
4. **Isolation Forest:** a range of `contamination` values tested in the same way.
5. **PCA:** the six features projected into two dimensions to visualise where the anomalies sit.

## Results

| Method | Parameters chosen | Anomalies flagged |
|---|---|---|
| IQR (statistical) | Outlier in 2 or more features | 422 (2.16%) |
| One-Class SVM | gamma = 0.5, nu = 0.03 | 737 (3.77%) |
| Isolation Forest | contamination = 0.03 | 587 (3.00%) |

<p align="center">
  <img src="images/one_class_svm_pca.png" width="48%" alt="One-Class SVM anomalies shown on a 2D PCA projection">
  <img src="images/isolation_forest_pca.png" width="48%" alt="Isolation Forest anomalies shown on a 2D PCA projection">
</p>

- **One-Class SVM** flags points spread through the main cluster as well as at its edges. It learns the overall shape of normal operation, so it picks up subtle, multi-feature deviations rather than only extreme values.
- **Isolation Forest** flags points that are quick to separate from the rest of the data, which tend to be the more pronounced, clearly unusual readings. Its anomalies sit more toward the edges of the cloud (63% lie more than 2 units from the centre, against 50% for One-Class SVM). The two models agree on 318 readings.
- Both plots use the same PCA projection of the standardised features, so they can be compared directly. The isolated reading on the far right has an extremely high coolant temperature. One-Class SVM flags it but Isolation Forest does not, which shows that Isolation Forest can miss a reading that is extreme on only one sensor.

## Recommendation

The business priority is to catch early, subtle changes that may signal gradual engine wear, before a fault develops. **One-Class SVM is recommended** because it is more sensitive to small departures from normal behaviour. Isolation Forest is better at spotting clear, obvious faults, but by the time those appear it may be too late to intervene.

## Repository contents

```
├── ship_engine_anomaly_detection.ipynb    # Full analysis notebook with outputs
├── report/
│   └── ship_engine_anomaly_detection_report.pdf   # Written report for stakeholders
├── images/                                # Charts used in this README
├── requirements.txt                       # Python packages needed to run the notebook
└── README.md
```

## How to run

The easiest way is to open the notebook in [Google Colab](https://colab.research.google.com/) (File > Upload notebook) and run all cells.

To run it on your own computer:

```bash
pip install -r requirements.txt
jupyter notebook ship_engine_anomaly_detection.ipynb
```

## About

Completed by **Sylvia Poon** as a mini-project for the University of Cambridge Data Science Career Accelerator (Course 1, Week 5). The business scenario is fictitious; the data set is real.
