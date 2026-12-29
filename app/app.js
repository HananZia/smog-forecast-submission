const dateInput = document.querySelector("#forecast-date");
const statusBox = document.querySelector("#status");
const errorBox = document.querySelector("#error");
const NS = "http://www.w3.org/2000/svg";

function formatDate(value, options = { day: "numeric", month: "short", year: "numeric" }) {
  return new Intl.DateTimeFormat(undefined, options).format(new Date(`${value}T00:00:00Z`));
}

function categoryClass(name) {
  return ({
    Good: "good",
    Moderate: "moderate",
    "Unhealthy for Sensitive Groups": "sensitive",
    Unhealthy: "unhealthy",
    "Very Unhealthy": "very-unhealthy",
    Hazardous: "hazardous",
  })[name] || "";
}

function setBadge(element, category) {
  element.textContent = category;
  element.className = `badge ${categoryClass(category)}`;
}

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function renderCard(prefix, value, category, advice) {
  setText(`${prefix}-value`, Math.round(value).toLocaleString());
  setBadge(document.getElementById(`${prefix}-category`), category);
  setText(`${prefix}-advice`, advice);
}

function svgElement(name, attrs = {}, text = "") {
  const element = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text) element.textContent = text;
  return element;
}

function renderChart(payload) {
  const svg = document.querySelector("#trend-chart");
  svg.replaceChildren();
  const width = 900;
  const height = 320;
  const pad = { top: 16, right: 22, bottom: 42, left: 54 };
  const all = [
    ...payload.history,
    { date: payload.selected_date, value: payload.measured.value },
    ...payload.forecasts.map(item => ({ date: item.date, value: item.value })),
    ...payload.actuals.filter(item => item.date > payload.selected_date),
  ];
  const start = Date.parse(`${payload.history[0]?.date || payload.selected_date}T00:00:00Z`);
  const end = Date.parse(`${payload.forecasts.at(-1)?.date || payload.selected_date}T00:00:00Z`);
  const maxValue = Math.max(50, ...all.map(item => item.value));
  const yMax = Math.ceil(maxValue / 50) * 50;
  const x = date => pad.left + ((Date.parse(`${date}T00:00:00Z`) - start) / Math.max(1, end - start)) * (width - pad.left - pad.right);
  const y = value => height - pad.bottom - (value / yMax) * (height - pad.top - pad.bottom);

  for (let tick = 0; tick <= 4; tick += 1) {
    const value = yMax * tick / 4;
    const yPosition = y(value);
    svg.append(svgElement("line", { x1: pad.left, y1: yPosition, x2: width - pad.right, y2: yPosition, class: "chart-grid" }));
    svg.append(svgElement("text", { x: pad.left - 10, y: yPosition + 4, "text-anchor": "end", class: "chart-axis" }, Math.round(value)));
  }

  const observed = payload.history.map(item => `${x(item.date)},${y(item.value)}`).join(" ");
  if (observed) svg.append(svgElement("polyline", { points: observed, class: "chart-line" }));
  for (const item of payload.history) {
    svg.append(svgElement("circle", { cx: x(item.date), cy: y(item.value), r: 2.5, class: "chart-point" }));
  }

  const forecastPoints = [
    { date: payload.selected_date, value: payload.measured.value },
    ...payload.forecasts,
  ];
  svg.append(svgElement("polyline", {
    points: forecastPoints.map(item => `${x(item.date)},${y(item.value)}`).join(" "),
    class: "forecast-line",
  }));
  for (const item of payload.forecasts) {
    svg.append(svgElement("circle", { cx: x(item.date), cy: y(item.value), r: 5, class: "forecast-point" }));
  }
  for (const item of payload.actuals) {
    svg.append(svgElement("circle", { cx: x(item.date), cy: y(item.value), r: 5, class: "actual-point" }));
  }

  const labels = new Set([payload.history[0]?.date, payload.selected_date, payload.forecasts.at(-1)?.date].filter(Boolean));
  for (const date of labels) {
    svg.append(svgElement("text", { x: x(date), y: height - 12, "text-anchor": "middle", class: "chart-axis" },
      formatDate(date, { day: "numeric", month: "short" })));
  }
  setText("chart-caption", `PM2.5 in µg/m³ · Showing observations from the 60 days before ${formatDate(payload.selected_date)} and the selected forecast.`);
}

function formatNumber(value, digits = 1) {
  return value === null || value === undefined || !Number.isFinite(value)
    ? "Unavailable"
    : value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function addCell(row, value) {
  const cell = document.createElement("td");
  cell.textContent = value;
  row.append(cell);
  return cell;
}

function renderAreas(payload) {
  const readings = payload.station_readings || [];
  const table = document.querySelector("#area-table");
  const chart = document.querySelector("#area-chart");
  table.replaceChildren();
  chart.replaceChildren();

  const current = readings.filter(item => item.age_minutes <= 48 * 60);
  const hazardous = current.filter(item => item.value > 225.4).length;
  const unhealthy = current.filter(item => item.value > 55.4 && item.value <= 225.4).length;
  const latest = payload.sources.station_readings_through
    ? new Date(payload.sources.station_readings_through.replace(" ", "T")).toLocaleString()
    : "Unavailable";
  setText("area-summary", `${current.length} sensor readings within 48 hours · latest ${latest}`);
  setText(
    "hazard-summary",
    current.length
      ? `${hazardous} areas are Hazardous and ${unhealthy} additional areas are Unhealthy or Very Unhealthy, based on individual sensors reporting within 48 hours.`
      : "No area sensors have reported within the last 48 hours."
  );
  document.querySelector("#hazard-summary").className =
    hazardous > 0 ? "muted area-summary-warning" : "muted";

  for (const item of readings) {
    const row = document.createElement("tr");
    addCell(row, item.area);
    addCell(row, `${formatNumber(item.value)} µg/m³`);
    const categoryCell = addCell(row, "");
    const categoryBadge = document.createElement("span");
    categoryBadge.className = `badge ${categoryClass(item.category)}`;
    categoryBadge.textContent = item.category;
    categoryCell.append(categoryBadge);
    addCell(row, `${formatDate(item.time.slice(0, 10))} ${item.time.slice(11, 16)}`);
    if (item.age_minutes > 48 * 60) row.classList.add("stale-row");
    table.append(row);
  }

  if (!readings.length) {
    const row = document.createElement("tr");
    const cell = addCell(row, "No individual sensor readings are available.");
    cell.colSpan = 4;
    table.append(row);
    setText("area-summary", "Sensor readings unavailable");
    return;
  }

  const shown = readings.slice(0, 12);
  const max = Math.max(1, ...shown.map(item => item.value));
  const left = 255;
  const barWidth = 570;
  shown.forEach((item, index) => {
    const y = 18 + index * 30;
    const label = item.area.length > 33 ? `${item.area.slice(0, 30)}…` : item.area;
    chart.append(svgElement("text", { x: left - 10, y: y + 15, "text-anchor": "end", class: "area-label" }, label));
    chart.append(svgElement("rect", {
      x: left,
      y,
      width: Math.max(2, (item.value / max) * barWidth),
      height: 19,
      rx: 4,
      class: `area-bar ${categoryClass(item.category)}`,
    }));
    chart.append(svgElement("text", {
      x: left + (item.value / max) * barWidth + 8,
      y: y + 15,
      class: "area-label",
    }, `${formatNumber(item.value)} · ${item.category}`));
  });
  chart.setAttribute("viewBox", `0 0 900 ${Math.max(390, shown.length * 30 + 28)}`);
}

function renderConditions(payload) {
  const conditions = payload.conditions;
  const metrics = [
    ["Mean temperature", conditions.temperature, "°C"],
    ["Relative humidity", conditions.humidity, "%"],
    ["Mean wind speed", conditions.wind_speed, "km/h"],
    ["Boundary layer", conditions.boundary_layer, "m"],
    ["Regional fire hotspots", conditions.fire_count, "detections"],
    ["Fire radiative power", conditions.fire_frp, "MW"],
    ["Upwind hotspots", conditions.upwind_fires, "detections"],
    ["Sensor areas in hazardous range", (payload.station_readings || []).filter(
      item => item.age_minutes <= 48 * 60 && item.value > 225.4
    ).length, "within the last 48 hours"],
  ];
  const container = document.querySelector("#hazard-metrics");
  container.replaceChildren();
  for (const [label, value, unit] of metrics) {
    const card = document.createElement("article");
    card.className = "metric";
    const heading = document.createElement("p");
    heading.className = "metric-label";
    heading.textContent = label;
    const amount = document.createElement("p");
    amount.className = "metric-value";
    amount.textContent = value === null ? "Unavailable" : `${formatNumber(value)} ${unit}`;
    card.append(heading, amount);
    container.append(card);
  }

  if (conditions.fire_data_available) {
    setText("fire-note", `Fire hotspot data is available for ${formatDate(payload.selected_date)}. Source coverage currently extends through ${formatDate(payload.sources.fire_through)}.`);
  } else {
    setText("fire-note", `Fire hotspot data is unavailable for ${formatDate(payload.selected_date)}; the latest downloaded fire data is through ${payload.sources.fire_through ? formatDate(payload.sources.fire_through) : "unknown"}. Missing data is not treated as zero fires.`);
  }

  const weatherTable = document.querySelector("#weather-table");
  weatherTable.replaceChildren();
  for (const forecast of payload.forecast_conditions) {
    const row = document.createElement("tr");
    addCell(row, forecast.horizon);
    addCell(row, formatDate(forecast.date));
    if (forecast.available) {
      addCell(row, `${formatNumber(forecast.temperature)} °C`);
      addCell(row, `${formatNumber(forecast.humidity)}%`);
      addCell(row, `${formatNumber(forecast.wind_speed)} km/h`);
      addCell(row, `${formatNumber(forecast.precipitation)} mm`);
    } else {
      const cell = addCell(row, "Forecast weather unavailable; model used imputed values.");
      cell.colSpan = 4;
    }
    weatherTable.append(row);
  }
}

function showStatus(payload) {
  const latest = formatDate(payload.sources.pm25_through);
  const age = payload.observation_age_days;
  statusBox.className = age > 2 ? "notice warning" : "notice";
  statusBox.textContent = age > 2
    ? `Stale sensor data: the latest complete PM2.5 reading is ${latest} (${age} days ago). These forecasts are anchored to that historical reading and are not current forecasts. Add OPENAQ_KEY to the local .env file, run python src/download_openaq.py --update, python src/download_live.py, and python src/build_dataset.py, then restart this dashboard.`
    : `Recent sensor data is available through ${latest}.`;

  setText("source-pm", latest);
  setText(
    "source-stations",
    payload.sources.station_readings_through
      ? new Date(payload.sources.station_readings_through.replace(" ", "T")).toLocaleString()
      : "Unavailable"
  );
  setText("source-weather", payload.sources.weather_through ? formatDate(payload.sources.weather_through) : "Unavailable");
  setText("source-forecast", payload.sources.weather_forecast_through ? formatDate(payload.sources.weather_forecast_through) : "Unavailable");
  setText("source-fires", payload.sources.fire_through ? formatDate(payload.sources.fire_through) : "Unavailable");
}

async function loadForecast(date) {
  errorBox.hidden = true;
  statusBox.textContent = "Loading forecast…";
  try {
    const query = date ? `?date=${encodeURIComponent(date)}` : "";
    const response = await fetch(`/api/forecast${query}`, { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `Request failed (${response.status}).`);

    dateInput.min = payload.date_min;
    dateInput.max = payload.date_max;
    dateInput.value = payload.selected_date;
    dateInput.disabled = false;
    setText("date-range", `Available readings: ${formatDate(payload.date_min)} – ${formatDate(payload.date_max)}`);
    showStatus(payload);

    renderCard("measured", payload.measured.value, payload.measured.category, payload.measured.advice);
    setText("measured-date", `Measured · ${formatDate(payload.selected_date)}`);
    for (const item of payload.forecasts) {
      const suffix = item.horizon === "24h" ? "24" : "48";
      const prefix = `forecast-${suffix}`;
      setText(`${prefix}-label`, `${item.horizon} forecast · ${formatDate(item.date)}`);
      setText(`${prefix}-value`, Math.round(item.value).toLocaleString());
      setBadge(document.getElementById(`${prefix}-category`), item.category);
      setText(`${prefix}-advice`, item.advice);
      const delta = `${item.delta >= 0 ? "+" : ""}${Math.round(item.delta)} vs measured`;
      const actual = item.actual === null ? "" : ` · Actual ${Math.round(item.actual)} µg/m³`;
      const weather = item.weather_available ? "" : " · Model used median weather because forecast weather was unavailable";
      setText(`${prefix}-note`, `${delta}${actual}${weather}`);
    }
    renderChart(payload);
    renderAreas(payload);
    renderConditions(payload);
    if (payload.missing_weather.length) {
      statusBox.textContent += ` Weather input is unavailable for ${payload.missing_weather.join(" and ")} ahead.`;
    }
  } catch (error) {
    statusBox.className = "notice error";
    statusBox.textContent = "Dashboard data could not be loaded.";
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  }
}

dateInput.addEventListener("change", () => loadForecast(dateInput.value));
loadForecast();
