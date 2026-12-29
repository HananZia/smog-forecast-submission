# Project notes (read this to understand what we built)

Goal: predict Lahore's PM2.5 (the tiny particles in smog) 24 and 48 hours ahead.

## Step 1: Getting data (src/download_*.py)

| File | What it holds | Where it comes from |
|---|---|---|
| data/raw/pm25_embassy.csv | hourly PM2.5, May 2019 to Mar 2025 | OpenAQ, US Embassy monitor (a proper reference instrument) |
| data/raw/pm25_lowcost.csv | hourly PM2.5, mid 2025 to now | OpenAQ, many cheap sensors around Lahore |
| data/raw/weather.csv | hourly temperature, wind, humidity, pressure, boundary layer height | Open-Meteo |
| data/raw/fires.csv | satellite fire hotspots over Punjab (Pakistan + India) | NASA FIRMS |

Why two PM2.5 sources? The Embassy monitor gives about 6 years of trustworthy
data, but it stopped in March 2025. The cheap sensors only started in mid 2025,
but they cover the winter of 2025-26. We train on the Embassy data and then use
the cheap sensors as a last, honest exam on a winter the model never saw.

Keys (OpenAQ and FIRMS) live in `.env`. Never share that file.

Words you will need in the viva:
- PM2.5: particles smaller than 2.5 micrometres, the main health danger in smog.
- Boundary layer height: how high the "lid" of mixed air is. Low lid = pollution trapped near the ground.
- Hotspot: a fire seen by a satellite. Burning crop stubble in Oct-Nov is a big smog source.

## Step 2: Cleaning and features (src/build_dataset.py)
- Removed impossible readings (0 or below, above 1000) and frozen sensors (same value 6+ hours).
- A day counts only if it has 18+ hourly readings. We did not invent values for missing days.
- One row per day. Features: PM2.5 today and before, weather, fires, time of year.
- "Upwind fires": fires within 400 km, in the direction the wind is coming from (within 45 degrees).
- Targets: average PM2.5 tomorrow (24h) and the day after (48h).

## Step 3: Training (src/train.py)
- Split by TIME: train to Feb 2023, validation to Feb 2024, test Mar 2024 to Mar 2025,
  then an extra exam on winter 2025-26 (cheap sensors). Random splitting would leak the future.
- Validation chooses the model. The test set is only for the final score.
- Models: two baselines (tomorrow = today, monthly average), Ridge, Random Forest,
  XGBoost, LightGBM, GRU (a small neural network that reads the last 14 days in order).
- Saved for the dashboard: best non-neural model on validation (Random Forest 24h,
  LightGBM 48h). This was version 1 only; the dashboard now uses version 2 (step 5).

## What we found (MAE = average size of the mistake in ug/m3, lower is better)
| | 24h test | 24h exam | 48h test | 48h exam |
|---|---|---|---|---|
| Tomorrow = today | 37.3 | 31.8 | 50.8 | 42.7 |
| Model in dashboard | 36.0 (RF) | 27.3 (RF) | 42.2 (LightGBM) | 35.7 (LightGBM) |
| GRU | 33.9 | 29.5 | 41.3 | 39.6 |

- At 24h the gain over "tomorrow = today" is small on the test year. Smog is very persistent.
- At 48h machine learning helps much more.
- The models UNDER-PREDICT extreme days (e.g. actual 630, predicted 260 on 14 Nov 2024).
- Fire features: helped on validation and on winter 2025-26, but NOT on the 2024-25 test
  year. So we say "the evidence is mixed", not "fires improve the forecast".
- SHAP: today's PM2.5 and last week's average matter most, then season, wind and pressure.

## Step 4: Explanations and dashboard
- src/explain.py makes the figures in reports/figures and lists the worst mistakes.
- app/dashboard.py uses data/dataset_live.csv, built from up to 25 sensors that are reporting now
  (many of the older ones stopped on 5 Dec 2026). These sensors are never used for scoring.
- If you share this folder, DELETE .env first (it holds your private keys).

## Step 5: Version 2 (src/improve.py) - this is what the dashboard uses now
Why: version 1 was no better than "tomorrow = today" in winter at 24h.
Rules fixed first: judge on 3 past years; keep a change only if winter error falls and
all-year error does not rise; choose on validation, not on the test year.
The test year has been scored more than once (v1, v2, GRU check), so treat the v2 gain as
possibly optimistic.
Kept: tomorrow's weather forecast (biggest help), last hours of PM2.5, winter weighting (24h),
wind-weighted fires (48h). Rejected: predicting the change from today.
Final model = average of Ridge, Random Forest, XGBoost, LightGBM.

| Test year | v1 | v2 |
|---|---|---|
| 24h error / winter error | 36.0 / 67.0 | 31.8 / 56.0 |
| 48h error / winter error | 42.2 / 75.3 | 41.2 / 70.8 |
| 24h / 48h category accuracy | 66.8% / 61.9% | 70.7% / 58.8% |

Weak points (say them first): the 48h gain over v1 could be chance; on winter 2025-26 the v2
average error is slightly higher than v1; extreme days are still under-predicted.

The result table above this section describes version 1.
Run order for v2: download_forecasts.py, improve.py, explain.py.

## Step 6: trying the GRU in version 2 (src/gru_experiment.py)
Gain on validation was tiny (24h winter error did not fall, 48h fell by 0.002). We kept the
average of 4. Be honest: by the "lowest score" rule the average of 5 wins very narrowly
(36.03 vs 36.07 at 24h, 41.77 vs 41.91 at 48h). Keeping 4 was our own judgement, made after
seeing the results.

## Viva questions to practise
1. Why not a random train/test split?
2. What is leakage, and how did we prevent it?
3. Why compare with "tomorrow = today"?
4. Why log of PM2.5? (So a few huge smog days do not dominate training.)
5. Why are extreme days under-predicted? (Very rare in training; trees cannot go beyond what they saw.)
6. What does SHAP tell us, and what does it NOT tell us? (Association, not cause.)

## How to run
    python src/refresh.py                  # latest data (fetches only new data)
    python src/build_dataset.py
    python src/train.py
    python src/download_forecasts.py
    python src/improve.py
    python src/explain.py
    streamlit run app/dashboard.py
