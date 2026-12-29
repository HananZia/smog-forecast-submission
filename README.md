# Lahore Smog Forecast

This project predicts Lahore's daily PM2.5 concentration 24 and 48 hours ahead. It includes a local web dashboard with daily trends, sensor-area readings, hazard context, and forecast weather; source code for preparing data and training models; and the datasets, trained models, and reports used by the project.

## Run the dashboard

The included data and model files are sufficient to start the dashboard; no API keys or data download are needed to open it. The page shows the date of the latest complete PM2.5 observation and warns when measurements are stale. A weather forecast by itself cannot replace a missing current PM2.5 measurement.

Python 3.11 is recommended. From the project directory, create and activate a virtual environment and install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In Command Prompt, activate the environment with:

```bat
.venv\Scripts\activate.bat
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and activate it with `source .venv/bin/activate`.

Start the local web dashboard from the project directory:

```powershell
python app/server.py
```

Open <http://127.0.0.1:8000> in your browser. The server binds to localhost only and uses Python's built-in HTTP server; stop it with `Ctrl+C`.

## Project contents

| Path | Purpose |
| --- | --- |
| `app/server.py`, `app/index.html`, `app/style.css`, `app/app.js` | Local forecast web dashboard |
| `src/` | Data downloads, dataset preparation, training, evaluation, and analysis scripts |
| `data/dataset_embassy.csv` | Daily dataset built from the Embassy monitor |
| `data/dataset_lowcost.csv` | Daily dataset built from low-cost sensors |
| `data/dataset_live.csv` | Dashboard dataset that includes recent live sensor readings |
| `data/raw/` | Hourly PM2.5, weather, fire, and forecast source data |
| `models/` | Serialized models loaded by the dashboard |
| `reports/` | Evaluation tables, figures, and the project report |
| `slides/` | Presentation slides |
| `tests/test_project.py` | Project tests |
| `NOTES.md` | Additional project methodology, results, limitations, and viva notes |
| `requirements.txt` | Python dependencies |

The existing datasets, model files, reports, and slides are intentionally not ignored by Git: they are project deliverables, and the dashboard uses the included data and models.

## Reproduce the workflow

Run commands from the project directory, with the virtual environment activated.

### Prepare and train

```text
python src/build_dataset.py
python src/train.py
python src/download_forecasts.py
python src/improve.py
python src/explain.py
```

`build_dataset.py` reads the files in `data/raw/` and writes the daily datasets under `data/`. `train.py` evaluates version 1 and saves models and evaluation outputs. `improve.py` runs the version 2 workflow and uses the archived weather forecasts. `explain.py` creates analysis figures and error summaries. The optional `python src/gru_experiment.py` runs a GRU comparison; that experiment was not adopted as the dashboard model.

`python src/compare_cams.py` is an additional comparison that requires an internet connection.

### Download source data

Historical source files are already included under `data/raw/`. To download them again, create a `.env` file in the project directory with your own API keys:

```dotenv
OPENAQ_KEY=your_openaq_api_key
FIRMS_KEY=your_nasa_firms_api_key
```

Do not commit or share `.env`; it is excluded by `.gitignore`. The OpenAQ scripts require `OPENAQ_KEY`, and the FIRMS script requires `FIRMS_KEY`. Open-Meteo downloads do not require a key.

For a full source-data download, run:

```text
python src/download_openaq.py
python src/download_weather.py
python src/download_fires.py
python src/download_forecasts.py
python src/build_dataset.py
```

The full OpenAQ download retrieves the Embassy history and low-cost sensor observations. `src/refresh.py` updates low-cost and live PM2.5 readings, weather, fires, and forecast data, then rebuilds the datasets. It requires both API keys above and the existing raw data files. Restart the dashboard after refreshing so it reloads the updated files and model inputs.

Weather observations and forecast files can also be updated without API keys:

```text
python src/download_weather.py
python src/download_forecasts.py
```

These downloads do not update PM2.5 sensor readings. To refresh those observations, the OpenAQ key must be available locally in `.env`; do not paste API keys into the dashboard or commit them.

To refresh live PM2.5 without downloading fire data, put `OPENAQ_KEY` in `.env` and run:

```text
python src/download_openaq.py --update
python src/download_live.py
python src/build_dataset.py
```

Restart `python app/server.py` after the dataset rebuild; the running dashboard keeps its startup data in memory.

## Tests

```text
python -m unittest tests.test_project -v
```

## Method and limitations

The models use time-based splits to avoid training on future observations. PM2.5 observations, weather, and regional fire activity contribute to daily features; the targets are the next day's and following day's PM2.5 averages. See `NOTES.md` and `reports/` for the detailed methodology, results, and analysis.

Forecasts are estimates, not official air-quality measurements or health guidance. Sensor coverage and data availability can change, and the model may underpredict rare extreme pollution events. The reported results are specific to the included data and evaluation periods.
