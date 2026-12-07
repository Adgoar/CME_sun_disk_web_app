"""
web_app.py
----------
Web version of app.py (Dash + Plotly) so it can run on Railway.
Same features: Sun disk, filters, value threshold (hh:mm:ss), statistics,
data table. Reuses data_loader.py unchanged apart from the column list.

Local test:  python web_app.py     ->  http://127.0.0.1:8050
Railway:     gunicorn web_app:server   (see Procfile)

Set the DATA_FILE environment variable to use a different Excel file.
"""

import datetime
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import (Dash, Input, Output, State, ctx, dash_table, dcc, html,
                  no_update)

from data_loader import filter_data, load_observations, to_seconds, value_columns

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.environ.get("DATA_FILE",
                           os.path.join(HERE, "CMEs_full_modified_test.xlsx"))
DATE_FMT = "%Y-%m-%d %H:%M"
GRID_STEP = 30

DF = load_observations(DATA_FILE)
VALUE_COLS = value_columns(DF)
TABLE_COLS = ["Date", "Coordinates"] + VALUE_COLS


# ----------------------------------------------------------------------
# Disk geometry (same projection as sun_disk.py, without matplotlib)
# ----------------------------------------------------------------------
def project(lon, lat):
    """(lon, lat) degrees -> (x, y, visible) on the face-on disk."""
    lon = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    phi = np.radians(np.asarray(lat, dtype=float))
    lam = np.radians(lon)
    return np.cos(phi) * np.sin(lam), np.sin(phi), np.abs(lon) <= 90.0


def _joined(lines):
    """Several lines in one trace, separated by None."""
    xs, ys = [], []
    for x, y in lines:
        xs += list(x) + [None]
        ys += list(y) + [None]
    return xs, ys


def _base_traces():
    t = np.linspace(-90, 90, 361)
    ang = np.linspace(0, 2 * np.pi, 361)

    disk = go.Scatter(x=np.cos(ang), y=np.sin(ang), mode="lines",
                      fill="toself", fillcolor="#ffe9a8",
                      line=dict(color="#d98200", width=2),
                      hoverinfo="skip", showlegend=False)

    lines = []
    for lon in np.arange(-90, 91, GRID_STEP):
        x, y, _ = project(np.full_like(t, lon), t)
        lines.append((x, y))
    for lat in np.arange(-90 + GRID_STEP, 90, GRID_STEP):
        x, y, _ = project(t, np.full_like(t, lat))
        lines.append((x, y))
    gx, gy = _joined(lines)
    grid = go.Scatter(x=gx, y=gy, mode="lines",
                      line=dict(color="rgba(120,120,120,0.5)", width=1),
                      hoverinfo="skip", showlegend=False)

    lx, ly, lt = [], [], []
    for lon in np.arange(-90 + GRID_STEP, 90, GRID_STEP):
        x, y, _ = project(lon, 0)
        lx.append(float(x)); ly.append(float(y) - 0.045); lt.append(f"{int(lon)}°")
    for lat in np.arange(-90 + GRID_STEP, 90, GRID_STEP):
        if lat == 0:
            continue
        x, y, _ = project(0, lat)
        lx.append(float(x) + 0.05); ly.append(float(y)); lt.append(f"{int(lat)}°")
    labels = go.Scatter(x=lx, y=ly, mode="text", text=lt,
                        textfont=dict(size=10, color="dimgray"),
                        hoverinfo="skip", showlegend=False)
    return [disk, grid, labels]


BASE_TRACES = _base_traces()


def make_figure(sub):
    """Disk + the filtered points. Returns (figure, number drawn)."""
    fig = go.Figure(BASE_TRACES)
    drawn = 0
    if len(sub):
        x, y, vis = project(sub["lon"].to_numpy(), sub["lat"].to_numpy())
        dates = [d.strftime(DATE_FMT) if pd.notna(d) else "(no date)"
                 for d in sub["Date"]]
        coords = sub["Coordinates"].astype(str).tolist()
        keep = np.where(vis)[0]
        drawn = len(keep)
        fig.add_trace(go.Scatter(
            x=x[keep], y=y[keep], mode="markers",
            marker=dict(size=9, color="crimson",
                        line=dict(color="black", width=0.8)),
            customdata=[[dates[i], coords[i]] for i in keep],
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
            showlegend=False))
    fig.update_layout(
        title="Sun (face-on view)", height=720,
        margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white",
        xaxis=dict(visible=False, range=[-1.08, 1.08]),
        yaxis=dict(visible=False, range=[-1.08, 1.08],
                   scaleanchor="x", scaleratio=1),
        dragmode="pan",
        uirevision="keep",  # keep the zoom when the filters change
    )
    return fig, drawn


# ----------------------------------------------------------------------
# Reading the filter inputs
# ----------------------------------------------------------------------
def parse_number(text, name):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name} must be a number (got '{text}').")


def parse_date(text, name, end_of_day=False):
    text = (text or "").strip()
    if not text:
        return None
    try:
        stamp = pd.Timestamp(text)
    except (ValueError, TypeError):
        raise ValueError(f"{name} is not a valid date (got '{text}'). "
                         f"Use YYYY-MM-DD.")
    if end_of_day and len(text) <= 10:  # "to 2024-05-03" includes that day
        stamp += pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return stamp


def parse_threshold(text):
    text = (text or "").strip()
    if not text:
        return 0
    seconds = to_seconds(text)
    if pd.isna(seconds):
        raise ValueError(f"Value threshold must be a time like 00:00:00 "
                         f"(got '{text}').")
    return seconds


def fmt_cell(value):
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, datetime.datetime):
        return value.strftime(DATE_FMT)
    return str(value)


def table_records(sub):
    out = sub[TABLE_COLS].copy()
    out["Date"] = out["Date"].map(fmt_cell)
    for col in VALUE_COLS:
        out[col] = out[col].map(fmt_cell)
    return out.to_dict("records")


def stats_text(sub):
    def one(series):
        mean, std = series.mean(), series.std()
        m = "–" if pd.isna(mean) else f"{mean:.2f}°"
        s = "–" if pd.isna(std) else f"{std:.2f}°"
        return m, s
    lon_m, lon_s = one(sub["lon"])
    lat_m, lat_s = one(sub["lat"])
    return [html.Div(f"Longitude: mean {lon_m}, std dev {lon_s}"),
            html.Div(f"Latitude: mean {lat_m}, std dev {lat_s}")]


# ----------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------
def field(id_, placeholder, width="110px"):
    return dcc.Input(id=id_, type="text", placeholder=placeholder,
                     style={"width": width, "marginRight": "6px"})


def box(title, *children):
    return html.Fieldset(
        [html.Legend(title, style={"fontWeight": "bold"}), *children],
        style={"marginBottom": "10px", "border": "1px solid #ccc",
               "borderRadius": "6px", "padding": "8px"})


app = Dash(__name__)
app.title = "Sun observations"
server = app.server  # gunicorn web_app:server

FILTER_IDS = ["date-from", "date-to", "lon-min", "lon-max",
              "lat-min", "lat-max"]

app.layout = html.Div(
    style={"display": "flex", "flexWrap": "wrap", "gap": "16px",
           "padding": "10px", "fontFamily": "sans-serif"},
    children=[
        html.Div(style={"flex": "1 1 480px", "minWidth": "320px"}, children=[
            dcc.Graph(id="disk", config={"scrollZoom": True,
                                         "displaylogo": False}),
        ]),
        html.Div(style={"flex": "1 1 520px", "minWidth": "320px"}, children=[
            box("Filters",
                html.Div(["Date ", field("date-from", "YYYY-MM-DD"),
                          " to ", field("date-to", "YYYY-MM-DD")],
                         style={"marginBottom": "6px"}),
                html.Div(["Longitude ", field("lon-min", "min", "70px"),
                          " to ", field("lon-max", "max", "70px")],
                         style={"marginBottom": "6px"}),
                html.Div(["Latitude ", field("lat-min", "min", "70px"),
                          " to ", field("lat-max", "max", "70px")])),
            box("Value filter",
                html.Div(["Value greater than ",
                          dcc.Input(id="threshold", type="text",
                                    value="00:00:00",
                                    style={"width": "90px"}),
                          " (hh:mm:ss, applies to the ticked columns)"],
                         style={"marginBottom": "6px"}),
                dcc.Checklist(id="value-cols", options=VALUE_COLS, value=[],
                              inline=True,
                              inputStyle={"marginRight": "4px"},
                              labelStyle={"marginRight": "14px"})),
            box("Statistics (filtered data)", html.Div(id="stats")),
            html.Div([html.Button("Apply filters", id="apply", n_clicks=0),
                      html.Button("Reset", id="reset", n_clicks=0,
                                  style={"marginLeft": "8px"}),
                      html.Span(id="status",
                                style={"marginLeft": "14px"})],
                     style={"marginBottom": "8px"}),
            html.Div(id="error", style={"color": "crimson",
                                        "marginBottom": "6px"}),
            dash_table.DataTable(
                id="table",
                columns=[{"name": c, "id": c} for c in TABLE_COLS],
                data=[], page_size=15, sort_action="native",
                style_table={"overflowX": "auto"},
                style_cell={"textAlign": "left", "padding": "4px 8px",
                            "fontSize": "13px", "minWidth": "80px"},
                style_header={"fontWeight": "bold"}),
        ]),
    ])


# ----------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------
@app.callback(
    [Output(i, "value") for i in FILTER_IDS]
    + [Output("threshold", "value"), Output("value-cols", "value")],
    Input("reset", "n_clicks"),
    prevent_initial_call=True,
)
def clear_inputs(_):
    return [""] * len(FILTER_IDS) + ["00:00:00", []]


@app.callback(
    Output("disk", "figure"),
    Output("table", "data"),
    Output("stats", "children"),
    Output("status", "children"),
    Output("error", "children"),
    Input("apply", "n_clicks"),
    Input("reset", "n_clicks"),
    State("date-from", "value"), State("date-to", "value"),
    State("lon-min", "value"), State("lon-max", "value"),
    State("lat-min", "value"), State("lat-max", "value"),
    State("threshold", "value"), State("value-cols", "value"),
)
def refresh(_a, _r, d_from, d_to, lon_min, lon_max, lat_min, lat_max,
            threshold, cols):
    filters = {}
    if ctx.triggered_id != "reset":  # reset (and first load) = no filters
        try:
            filters = dict(
                date_from=parse_date(d_from, "Date from"),
                date_to=parse_date(d_to, "Date to", end_of_day=True),
                lon_min=parse_number(lon_min, "Longitude min"),
                lon_max=parse_number(lon_max, "Longitude max"),
                lat_min=parse_number(lat_min, "Latitude min"),
                lat_max=parse_number(lat_max, "Latitude max"),
                value_cols=cols or [],
                min_value=parse_threshold(threshold),
            )
        except ValueError as err:
            return no_update, no_update, no_update, no_update, str(err)

    sub = filter_data(DF, **filters)
    fig, drawn = make_figure(sub)
    status = f"{len(sub)} of {len(DF)} rows, {drawn} on the visible disk"
    return fig, table_records(sub), stats_text(sub), status, ""


if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 8050)))
