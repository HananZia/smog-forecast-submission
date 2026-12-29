import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = f"{ROOT}/reports/figures"
NAVY = RGBColor(0x14, 0x2D, 0x4C)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def slide(title, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(1)).text_frame
    box.word_wrap = True
    p = box.paragraphs[0]; p.text = title
    p.font.size, p.font.bold, p.font.color.rgb = Pt(32), True, NAVY
    s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(s, items, top=1.6, height=5.3, size=22):
    tf = s.shapes.add_textbox(Inches(0.8), Inches(top), Inches(11.7), Inches(height)).text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "•  " + text; p.font.size = Pt(size); p.space_after = Pt(14)


def table(s, rows, top=1.6):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(0.8), Inches(top), Inches(11.7),
                           Inches(0.5 * len(rows))).table
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = t.cell(r, c); cell.text = value
            cell.text_frame.paragraphs[0].font.size = Pt(18)


s = slide("Smog Forecasting for Lahore Using Machine Learning", "Mueed: introduce the group.")
bullets(s, ["Predicting PM2.5 one and two days ahead", "Machine Learning  |  Instructor: Dr. Imran Malik",
            "Abdul Mueed (501166), Hanan Zia (515271), Shuja Naveed (502379)"], top=2.6, size=24)

s = slide("The problem", "Mueed. PM2.5 = particles under 2.5 micrometres.")
bullets(s, ["Winter smog in Lahore harms health, transport and schooling",
            "People mostly see the current air quality, not tomorrow's",
            "Task: at the end of day t, predict average PM2.5 of day t+1 and t+2",
            "Above 225.4 µg/m³ is 'Hazardous' (US EPA)"])

s = slide("Data", "Mueed. Explain cleaning: impossible values, frozen sensors, 18 hour rule, no invented values.")
table(s, [["Data", "Source", "Period"],
          ["PM2.5 (main)", "US Embassy monitor (OpenAQ)", "May 2019 to Mar 2025"],
          ["PM2.5 (extra exam)", "Low-cost sensors (OpenAQ)", "from May 2025"],
          ["Weather and past forecasts", "Open-Meteo", "forecasts from 2024"],
          ["Fires", "NASA FIRMS satellite", "Punjab, both sides"]])
bullets(s, ["About 29% of Embassy days are missing; we did not fill them"], top=4.9, height=1)

s = slide("Testing without cheating", "Hanan. Leakage = using information from the future.")
bullets(s, ["Split by time, never randomly", "Test year: March 2024 to March 2025",
            "Must beat persistence: 'tomorrow = today'",
            "Version 2 was tested with the weather forecast that existed at the time"])

s = slide("Version 1: model comparison (test year, MAE)", "Hanan. Lower is better. In winter at 24h we did not beat the simple guess.")
table(s, [["Model", "24h", "24h winter", "48h", "48h winter"],
          ["Tomorrow = today", "37.3", "65.3", "50.8", "86.6"], ["Ridge", "41.9", "80.2", "45.1", "81.5"],
          ["Random Forest", "36.0", "67.0", "42.5", "75.9"], ["XGBoost", "36.9", "70.5", "43.0", "78.2"],
          ["LightGBM", "36.8", "69.3", "42.2", "75.3"], ["GRU (neural network)", "33.9", "58.7", "41.3", "71.5"]])

s = slide("Version 2: what we changed", "Hanan. Rules were fixed before the experiments. Validation: three past years.")
bullets(s, ["Keep a change only if winter error falls and all-year error does not rise",
            "Kept: target day weather forecast, last hours of PM2.5",
            "Kept for one horizon: winter weighting (24h), wind-weighted fires (48h)",
            "Rejected: predicting the change from today",
            "Final model: average of Ridge, Random Forest, XGBoost, LightGBM", "Also tried adding the GRU: no real validation gain, so not adopted"])

s = slide("Results (test year)", "Hanan. Say: 48h gain over version 1 could be chance, and category accuracy fell at 48h.")
table(s, [["Measure", "24h V1", "24h V2", "48h V1", "48h V2"],
          ["MAE", "36.0", "31.8", "42.2", "41.2"], ["Winter MAE", "67.0", "56.0", "75.3", "70.8"],
          ["Category accuracy", "66.8%", "70.7%", "61.9%", "58.8%"],
          ["Hazardous days caught", "89%", "98%", "82%", "96%"],
          ["Hazardous warnings correct", "73%", "74%", "66%", "63%"]])
bullets(s, ["Winter 2025-26 (different sensors): V2 error slightly higher than V1"], top=5.0, height=1)

s = slide("Compared with CAMS (global model)", "Shuja. CAMS was corrected by one factor (1.76) learned before the test year.")
table(s, [["Test year", "Ours", "CAMS corrected", "Tomorrow = today"],
          ["24h MAE", "31.8", "44.3", "37.3"], ["24h winter MAE", "56.0", "65.7", "65.3"],
          ["48h MAE", "41.2", "44.4", "50.8"], ["48h winter MAE", "70.8", "64.7", "86.6"]])
bullets(s, ["Clearly better at 24h; close at 48h, where CAMS is better in winter"], top=4.7, height=1)

s = slide("Other Lahore work", "Shuja. Different data and periods, so not a strict ranking.")
bullets(s, ["Journal papers: LSTM on Embassy data (2022), tree ensemble for same-day estimation (2026)",
            "Public projects report about 15% to 21% gain over persistence for next day, with full winters",
            "Ours: 15% with real weather forecasts",
            "We do not claim to be the best; our strength is testing as in real use"])

s = slide("What drives the forecast (SHAP)", "Shuja. SHAP shows what the model uses, not proof of cause.")
for i, h in enumerate(("24h", "48h")):
    s.shapes.add_picture(f"{FIG}/v2_shap_{h}.png", Inches(0.5 + 6.3 * i), Inches(1.6), width=Inches(6))

s = slide("Where it fails", "Shuja. 14 Nov 2024: actual 630, predicted 339.")
s.shapes.add_picture(f"{FIG}/v2_test_24h.png", Inches(0.6), Inches(1.5), width=Inches(12.1))
bullets(s, ["Extreme spikes are still under-predicted"], top=5.9, height=1)

s = slide("Dashboard (live demo)", "Shuja. Run: streamlit run app/dashboard.py. Take a screenshot as backup.")
bullets(s, ["Latest measured PM2.5", "Forecast for 1 and 2 days ahead with health advice",
            "Main factors behind each forecast", "Last 60 days"])

s = slide("Limitations and future work", "Mueed, then questions.")
bullets(s, ["One main monitor; low-cost sensors are less accurate",
            "Live dashboard accuracy has not been measured",
            "Version 2 was designed after seeing version 1 test results",
            "Next: forecast ranges, more stations, a season of live testing",
            "AI coding assistant used for code and drafts"])

prs.save(f"{ROOT}/slides/smog_forecast.pptx")
print(len(prs.slides), "slides")
