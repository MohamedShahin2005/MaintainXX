<p align="center">
  <img src="Project/logo.png" alt="MaintainX logo" width="160">
</p>

# MaintainX

**MaintainX** is a predictive-maintenance dashboard for industrial calorimetry equipment
(DSC and infrared thermal sensors). From 22 sensor readings it tells you:

- whether a machine **needs maintenance**, and how likely that is,
- the **fault state** (Normal, Warning or Critical),
- an **anomaly score** (0 = usual readings, 1 = very unusual),
- the **remaining useful life** in hours.

It is a university project built with Python, scikit-learn, XGBoost and Streamlit.

---

## 🎥 Demo

[▶️ Watch Demo](https://drive.google.com/file/d/1_DdkcOXdrb7BloZUAuxFJTiETRTyAccF/view)

[🚀 Live App](https://maintainx.streamlit.app/)

---

## Features

| Page | What it does |
|---|---|
| **Dashboard** | Shows the accuracy and error of every model, and how they were trained. |
| **Single Machine** | Enter the 22 readings (text box or slider) and get a diagnosis. Buttons load typical normal, warning and critical machines from the dataset, so you can try it quickly. A warning appears when a reading is outside the range the models were trained on. |
| **Batch Scan** | Upload a CSV of many machines, get every prediction, and download the scored file. A sample CSV is available to see the required format. |
| **Analytics** | Charts of fault states, anomaly scores, remaining useful life and average sensor values per state, for the main dataset or the last uploaded batch. |
| **Reports** | History of every prediction made in the current session, downloadable as CSV. |

## Market readiness

### Value proposition

MaintainX turns 22 sensor readings into one clear answer: does this machine need maintenance, how urgent is it, and how many hours of useful life are left? It is free, runs in a web browser, and needs no technical knowledge.

### Comparison with existing tools

| Tool | What it does | Price |
|---|---|---|
| **MaintainX (this project)** | Predicts maintenance need, fault state and useful life from sensor readings | Free |
| Siemens Senseye PdM | Real-time predictive maintenance for large companies | From $7.50 per month |
| IBM Maximo Application Suite | Full asset management platform | From $3,150 per month |

Those tools connect to live equipment and send alerts. MaintainX is simpler: a free starting point for labs, students and small plants. (Prices are from [Capterra](https://www.capterra.com), December 2026, and may change.)

### Business and sustainability idea

- **Business:** keep the app free for universities and labs, and offer a paid plan for factories with live sensors, alerts and saved history.
- **Sustainability:** finding faults early means fewer sudden breakdowns, less wasted material and energy, and longer equipment life.

## How to run

You need Python 3.11 or newer (tested with Python 3.13).

```bash
cd Project
pip install -r requirements.txt
streamlit run app.py
```

The exact `scikit-learn`, `xgboost` and `imbalanced-learn` versions in `requirements.txt` matter:
the saved `.pkl` models were trained with them.

## Models

Each model reads the same 22 sensor readings. Scores are measured on a held-out 20% test set.

| Prediction | Algorithm | Score |
|---|---|---|
| Maintenance required (yes / no) | XGBoost with SMOTE (balances the classes) | 96.0% accuracy, F1 0.956 |
| Fault state (Warning / Critical, for machines that need maintenance) | Logistic regression | 95.8% accuracy, F1 0.946 |
| Anomaly score | Linear regression | R² 0.962, MAE 0.029 |
| Remaining useful life | Linear regression | R² 0.839, MAE 81.4 h |

To train everything again (this also rewrites `metrics.json` and `metadata.json`):

```bash
cd Project
python train_models.py
```

## Project structure

```
MaintainX/
├── README.md
└── Project/
    ├── app.py                  Streamlit app (all five pages)
    ├── train_models.py         Trains and saves the four models
    ├── common.py               Column names, file paths and data cleaning shared by both
    ├── requirements.txt
    ├── industrial_calorimetric_predictive_maintenance_dataset.csv   5,000 readings from 30 machines
    ├── maintenance_model.pkl, fault_state_model.pkl,
    │   anomaly_model.pkl, remaining_useful_life_h.pkl               Trained models
    ├── metrics.json, metadata.json                                  Written by the training script
    └── logo.png
```

## Batch CSV format

The uploaded file needs these 22 columns (extra columns are kept in the output):

`ambient_temperature_c`, `ambient_humidity_pct`, `dsc_heat_flow_mw`, `sample_temperature_c`,
`reference_temperature_c`, `thermal_gradient_c`, `heating_rate_c_min`, `cooling_rate_c_min`,
`infrared_mean_temp_c`, `infrared_max_temp_c`, `thermal_hotspot_area_pct`,
`phase_transition_onset_c`, `phase_transition_peak_c`, `transition_enthalpy_j_g`,
`heat_dissipation_rate_w`, `sensor_voltage_v`, `sensor_current_ma`, `vibration_level_mm_s`,
`mqtt_latency_ms`, `packet_loss_pct`, `edge_cpu_usage_pct`, `rolling_noise_index`

All values must be numbers. If a row has a missing or invalid value, the app names the column and the row.
