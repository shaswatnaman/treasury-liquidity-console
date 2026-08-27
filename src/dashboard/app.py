"""
Plotly Dash treasury console.

Tabs:
  1. Forecast — segment selector, model selector, confidence-band chart,
                actual-vs-predicted backtest overlay
  2. Stress    — scenario sliders, live days-of-coverage gauge
  3. Backtest  — model comparison table per segment (MAPE / pinball loss)
  4. Monitoring — rolling MAPE drift chart and threshold indicator

All data is fetched from the FastAPI service so the dashboard is
stateless and can be deployed independently.
"""

from __future__ import annotations

import os

import dash
import dash_bootstrap_components as dbc
import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html

API_BASE = os.getenv("API_BASE", "http://localhost:8000/api/v1")

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.SLATE],
    title="Treasury Liquidity Console",
    suppress_callback_exceptions=True,
)

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

SEGMENTS = ["demand_deposits", "savings", "time_deposits", "brokered_deposits"]
MODELS   = ["seasonal_naive", "holt_winters", "sarima", "lgbm_quantile"]


def _card(children, **kwargs):
    return dbc.Card(dbc.CardBody(children), className="mb-3 shadow-sm", **kwargs)


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------

app.layout = dbc.Container(
    fluid=True,
    children=[
        dbc.Row(
            dbc.Col(
                html.H3("Treasury Liquidity Forecasting & Stress-Test Console",
                        className="text-light py-3"),
                width=12,
            )
        ),
        dbc.Tabs(
            id="main-tabs",
            active_tab="tab-forecast",
            children=[
                dbc.Tab(label="Forecast", tab_id="tab-forecast"),
                dbc.Tab(label="Stress Test", tab_id="tab-stress"),
                dbc.Tab(label="Backtest", tab_id="tab-backtest"),
                dbc.Tab(label="Monitoring", tab_id="tab-monitoring"),
            ],
        ),
        html.Div(id="tab-content", className="mt-3"),
    ],
    style={"backgroundColor": "#1a1a2e", "minHeight": "100vh"},
)


# ---------------------------------------------------------------------------
# Tab rendering
# ---------------------------------------------------------------------------

@app.callback(Output("tab-content", "children"), Input("main-tabs", "active_tab"))
def render_tab(tab: str):
    if tab == "tab-forecast":
        return _forecast_layout()
    elif tab == "tab-stress":
        return _stress_layout()
    elif tab == "tab-backtest":
        return _backtest_layout()
    elif tab == "tab-monitoring":
        return _monitoring_layout()
    return html.Div("Unknown tab")


# ===========================================================================
# TAB 1 — FORECAST
# ===========================================================================

def _forecast_layout():
    return dbc.Row([
        dbc.Col([
            _card([
                dbc.Label("Segment", color="light"),
                dcc.Dropdown(id="fc-segment", options=[{"label": s, "value": s} for s in SEGMENTS],
                             value="demand_deposits", clearable=False,
                             style={"color": "#000"}),
                html.Br(),
                dbc.Label("Model", color="light"),
                dcc.Dropdown(id="fc-model", options=[{"label": m, "value": m} for m in MODELS],
                             value="holt_winters", clearable=False,
                             style={"color": "#000"}),
                html.Br(),
                dbc.Label("Horizon (days)", color="light"),
                dcc.Slider(id="fc-horizon", min=5, max=60, step=5, value=30,
                           marks={i: str(i) for i in range(5, 65, 10)}),
                html.Br(),
                dbc.Button("Run Forecast", id="fc-run", color="primary", className="w-100"),
            ])
        ], width=3),
        dbc.Col([
            _card([dcc.Graph(id="fc-chart", style={"height": "420px"})]),
            _card([dcc.Graph(id="fc-backtest-chart", style={"height": "260px"})]),
        ], width=9),
    ])


@app.callback(
    Output("fc-chart", "figure"),
    Output("fc-backtest-chart", "figure"),
    Input("fc-run", "n_clicks"),
    State("fc-segment", "value"),
    State("fc-model", "value"),
    State("fc-horizon", "value"),
    prevent_initial_call=False,
)
def update_forecast(n_clicks, segment, model, horizon):
    try:
        resp = httpx.post(f"{API_BASE}/forecast/", json={
            "segment": segment, "model_name": model, "horizon_days": horizon
        }, timeout=30)
        data = resp.json()
    except Exception as exc:
        empty = go.Figure().add_annotation(text=f"API error: {exc}", showarrow=False)
        return empty, empty

    if "detail" in data:
        empty = go.Figure().add_annotation(text=str(data["detail"]), showarrow=False)
        return empty, empty

    fc = data["forecast"]
    dates  = [f["target_date"] for f in fc]
    points = [f["point_forecast"] for f in fc]
    l80    = [f["lower_80"] for f in fc]
    u80    = [f["upper_80"] for f in fc]
    l95    = [f["lower_95"] for f in fc]
    u95    = [f["upper_95"] for f in fc]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=dates + dates[::-1], y=u95 + l95[::-1],
                                fill="toself", fillcolor="rgba(99,110,250,0.10)",
                                line=dict(color="rgba(0,0,0,0)"), name="95 % PI"))
    fig_fc.add_trace(go.Scatter(x=dates + dates[::-1], y=u80 + l80[::-1],
                                fill="toself", fillcolor="rgba(99,110,250,0.22)",
                                line=dict(color="rgba(0,0,0,0)"), name="80 % PI"))
    fig_fc.add_trace(go.Scatter(x=dates, y=points, mode="lines+markers",
                                line=dict(color="#636efa", width=2), name="Forecast"))
    fig_fc.update_layout(
        template="plotly_dark", title=f"{segment} — {model} | {horizon}-day forecast",
        xaxis_title="Date", yaxis_title="Net Flow ($ mm)", legend=dict(orientation="h"),
        margin=dict(t=50, b=30, l=50, r=20),
    )

    # Backtest summary from DB
    try:
        bt_resp = httpx.get(f"{API_BASE.replace('/api/v1', '')}/api/v1/backtest/summary", timeout=10)
        bt_data = bt_resp.json().get("rows", [])
        df_bt = pd.DataFrame(bt_data)
        df_bt = df_bt[df_bt["segment"] == segment] if not df_bt.empty else df_bt
    except Exception:
        df_bt = pd.DataFrame()

    if df_bt.empty:
        fig_bt = go.Figure().add_annotation(
            text="No backtest results yet. Run backtests from CLI.", showarrow=False)
        fig_bt.update_layout(template="plotly_dark", margin=dict(t=40, b=20))
        return fig_fc, fig_bt

    fig_bt = go.Figure()
    fig_bt.add_trace(go.Bar(x=df_bt["model_name"], y=df_bt["mean_mape"],
                            name="MAPE", marker_color="#ef553b"))
    fig_bt.add_trace(go.Bar(x=df_bt["model_name"], y=df_bt["mean_pinball_80"],
                            name="Pinball 80", marker_color="#00cc96"))
    fig_bt.update_layout(
        template="plotly_dark", title=f"{segment} — Backtest accuracy (lower = better)",
        barmode="group", legend=dict(orientation="h"), margin=dict(t=40, b=20),
    )
    return fig_fc, fig_bt


# ===========================================================================
# TAB 2 — STRESS TEST
# ===========================================================================

def _stress_layout():
    return dbc.Row([
        dbc.Col([
            _card([
                dbc.Label("Scenario preset", color="light"),
                dcc.Dropdown(
                    id="st-preset",
                    options=[
                        {"label": "Custom",             "value": "custom"},
                        {"label": "Baseline (mild)",    "value": "baseline"},
                        {"label": "2008 Crisis",        "value": "historical_2008"},
                        {"label": "2020 COVID",         "value": "historical_2020"},
                    ],
                    value="custom", clearable=False, style={"color": "#000"},
                ),
                html.Hr(style={"borderColor": "#444"}),
                dbc.Label("Demand runoff % per day", color="light"),
                dcc.Slider(id="st-demand", min=0, max=10, step=0.5, value=2.5,
                           marks={i: f"{i}%" for i in range(0, 11, 2)},
                           tooltip={"always_visible": True, "placement": "bottom"}),
                html.Br(),
                dbc.Label("Brokered runoff % per day", color="light"),
                dcc.Slider(id="st-brokered", min=0, max=20, step=1, value=8,
                           marks={i: f"{i}%" for i in range(0, 21, 5)},
                           tooltip={"always_visible": True, "placement": "bottom"}),
                html.Br(),
                dbc.Label("Rate shock (bps)", color="light"),
                dcc.Slider(id="st-rate", min=-300, max=300, step=25, value=150,
                           marks={i: str(i) for i in range(-300, 301, 100)},
                           tooltip={"always_visible": True, "placement": "bottom"}),
                html.Br(),
                dbc.Label("Horizon (days)", color="light"),
                dcc.Slider(id="st-horizon", min=5, max=90, step=5, value=30,
                           marks={i: str(i) for i in range(5, 91, 15)},
                           tooltip={"always_visible": True, "placement": "bottom"}),
                html.Br(),
                dbc.Label("Simulations", color="light"),
                dcc.Slider(id="st-nsims", min=200, max=5000, step=200, value=1000,
                           marks={i: str(i) for i in range(0, 5001, 1000)},
                           tooltip={"always_visible": True, "placement": "bottom"}),
                html.Br(),
                dbc.Button("Run Stress Test", id="st-run", color="danger", className="w-100"),
            ])
        ], width=3),
        dbc.Col([
            dbc.Row([
                dbc.Col(_card([
                    dcc.Graph(id="st-gauge", style={"height": "300px"}),
                ]), width=5),
                dbc.Col(_card([
                    html.Div(id="st-result-text", className="text-light p-2"),
                ]), width=7),
            ]),
            _card([dcc.Graph(id="st-fan-chart", style={"height": "320px"})]),
        ], width=9),
    ])


PRESET_PARAMS = {
    "baseline":       {"demand": 0.5, "brokered": 1.0, "rate": 0,   "horizon": 30},
    "historical_2008":{"demand": 2.5, "brokered": 8.0, "rate": 150, "horizon": 30},
    "historical_2020":{"demand": 0.5, "brokered": 5.0, "rate": -200,"horizon": 30},
    "custom":         {"demand": 2.5, "brokered": 8.0, "rate": 150, "horizon": 30},
}


@app.callback(
    Output("st-demand",  "value"),
    Output("st-brokered","value"),
    Output("st-rate",    "value"),
    Output("st-horizon", "value"),
    Input("st-preset", "value"),
)
def load_preset(preset):
    p = PRESET_PARAMS.get(preset, PRESET_PARAMS["custom"])
    return p["demand"], p["brokered"], p["rate"], p["horizon"]


@app.callback(
    Output("st-gauge",       "figure"),
    Output("st-fan-chart",   "figure"),
    Output("st-result-text", "children"),
    Input("st-run", "n_clicks"),
    State("st-preset",   "value"),
    State("st-demand",   "value"),
    State("st-brokered", "value"),
    State("st-rate",     "value"),
    State("st-horizon",  "value"),
    State("st-nsims",    "value"),
    prevent_initial_call=True,
)
def run_stress(n_clicks, preset, demand, brokered, rate, horizon, nsims):
    payload = {
        "scenario_name": preset,
        "horizon_days":  int(horizon),
        "rate_shock_bps": float(rate),
        "n_simulations": int(nsims),
        "segment_runoffs": {
            "demand_deposits":  demand / 100,
            "savings":          demand * 0.4 / 100,
            "time_deposits":    demand * 0.6 / 100,
            "brokered_deposits": brokered / 100,
        },
    }
    try:
        resp = httpx.post(f"{API_BASE}/stress/run", json=payload, timeout=60)
        r = resp.json()
    except Exception as exc:
        empty = go.Figure().add_annotation(text=f"API error: {exc}", showarrow=False)
        return empty, empty, f"Error: {exc}"

    if "detail" in r:
        empty = go.Figure()
        return empty, empty, str(r["detail"])

    p50 = r["days_p50"]
    p05 = r["days_p05"]
    p95 = r["days_p95"]
    threshold = r["threshold_days"]
    passes = r["passes_threshold"]

    # Gauge
    gauge_color = "#00cc96" if passes else "#ef553b"
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=p50,
        delta={"reference": threshold, "valueformat": ".1f"},
        gauge={
            "axis": {"range": [0, max(threshold * 2, p95 + 5)]},
            "bar": {"color": gauge_color},
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.75,
                "value": threshold,
            },
            "steps": [
                {"range": [0, threshold * 0.5], "color": "#3d0000"},
                {"range": [threshold * 0.5, threshold], "color": "#3d2000"},
                {"range": [threshold, threshold * 2], "color": "#003d00"},
            ],
        },
        number={"suffix": " days", "valueformat": ".1f"},
        title={"text": "Days of Coverage (median)", "font": {"size": 16}},
    ))
    fig_gauge.update_layout(
        template="plotly_dark", height=300,
        margin=dict(t=40, b=20, l=30, r=30),
    )

    # Fan chart — approximate with percentile bounds
    days = list(range(1, int(horizon) + 1))
    p5_line  = [p05 / horizon * d for d in days]
    p50_line = [p50 / horizon * d for d in days]
    p95_line = [p95 / horizon * d for d in days]
    hqla_line = [r["available_hqla_mm"]] * len(days)

    fig_fan = go.Figure()
    fig_fan.add_trace(go.Scatter(
        x=days + days[::-1], y=p95_line + p5_line[::-1],
        fill="toself", fillcolor="rgba(239,85,59,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="5th–95th pct range",
    ))
    fig_fan.add_trace(go.Scatter(x=days, y=p50_line, mode="lines",
                                 line=dict(color="#ef553b", width=2), name="Median coverage"))
    fig_fan.add_trace(go.Scatter(x=days, y=hqla_line, mode="lines",
                                 line=dict(color="#ffa15a", width=2, dash="dash"),
                                 name="HQLA buffer"))
    fig_fan.add_vline(x=threshold, line_width=2, line_dash="dot", line_color="white",
                      annotation_text=f"Threshold ({threshold}d)", annotation_position="top right")
    fig_fan.update_layout(
        template="plotly_dark",
        title="Stressed Cumulative Coverage vs. HQLA Buffer",
        xaxis_title="Day", yaxis_title="$ mm",
        legend=dict(orientation="h"), margin=dict(t=50, b=30, l=50, r=20),
    )

    status_badge = dbc.Badge("PASS ✓", color="success", className="fs-5") if passes \
        else dbc.Badge("FAIL ✗", color="danger", className="fs-5")

    summary = dbc.Table([
        html.Tbody([
            html.Tr([html.Td("Coverage (p05)"), html.Td(f"{p05:.1f} days")]),
            html.Tr([html.Td("Coverage (p50)"), html.Td(f"{p50:.1f} days")]),
            html.Tr([html.Td("Coverage (p95)"), html.Td(f"{p95:.1f} days")]),
            html.Tr([html.Td("HQLA available"), html.Td(f"${r['available_hqla_mm']:,.0f} mm")]),
            html.Tr([html.Td("Buffer @ threshold"), html.Td(f"${r['buffer_at_threshold_mm']:,.0f} mm")]),
            html.Tr([html.Td("Regulatory threshold"), html.Td(f"{threshold} days")]),
            html.Tr([html.Td("Result"), html.Td(status_badge)]),
        ])
    ], bordered=True, dark=True, hover=True, size="sm", className="mt-2")

    return fig_gauge, fig_fan, summary


# ===========================================================================
# TAB 3 — BACKTEST
# ===========================================================================

def _backtest_layout():
    return _card([
        dbc.Button("Refresh backtest results", id="bt-refresh", color="secondary", className="mb-3"),
        html.Div(id="bt-table"),
    ])


@app.callback(Output("bt-table", "children"), Input("bt-refresh", "n_clicks"))
def refresh_backtest(n_clicks):
    try:
        resp = httpx.get(f"{API_BASE.replace('/api/v1','')}/api/v1/backtest/summary", timeout=10)
        rows = resp.json().get("rows", [])
    except Exception as exc:
        return html.P(f"Error: {exc}", className="text-danger")

    if not rows:
        return html.P("No backtest results yet. Run: python -m src.forecasting.backtester",
                      className="text-warning")

    df = pd.DataFrame(rows)
    df["mean_mape"]     = df["mean_mape"].map(lambda x: f"{x:.4f}")
    df["mean_rmse"]     = df["mean_rmse"].map(lambda x: f"{x:.2f}")
    df["mean_pinball_80"] = df["mean_pinball_80"].map(lambda x: f"{x:.4f}")

    header = html.Thead(html.Tr([html.Th(c) for c in df.columns]))
    body   = html.Tbody([html.Tr([html.Td(v) for v in row]) for row in df.values])
    return dbc.Table([header, body], bordered=True, dark=True, hover=True, striped=True)


# ===========================================================================
# TAB 4 — MONITORING
# ===========================================================================

def _monitoring_layout():
    return _card([
        dbc.Button("Refresh drift log", id="mon-refresh", color="secondary", className="mb-3"),
        dcc.Graph(id="mon-chart", style={"height": "380px"}),
        html.Div(id="mon-status", className="mt-2"),
    ])


@app.callback(
    Output("mon-chart",  "figure"),
    Output("mon-status", "children"),
    Input("mon-refresh", "n_clicks"),
)
def refresh_monitoring(n_clicks):
    from src.ingestion.loader import get_engine
    from sqlalchemy import text

    try:
        engine = get_engine()
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT logged_at, model_name, segment, window_mape, threshold, flagged "
                     "FROM drift_log ORDER BY logged_at DESC LIMIT 200")
            ).fetchall()
    except Exception as exc:
        empty = go.Figure().add_annotation(text=f"DB error: {exc}", showarrow=False)
        return empty, html.P(str(exc), className="text-danger")

    if not rows:
        empty = go.Figure().add_annotation(text="No drift events logged yet.", showarrow=False)
        empty.update_layout(template="plotly_dark")
        return empty, html.P("Drift monitoring has not run yet.", className="text-warning")

    df = pd.DataFrame(rows, columns=["logged_at","model_name","segment","window_mape","threshold","flagged"])
    fig = go.Figure()
    for model in df["model_name"].unique():
        sub = df[df["model_name"] == model]
        fig.add_trace(go.Scatter(x=sub["logged_at"], y=sub["window_mape"],
                                 mode="lines+markers", name=model))

    if not df["threshold"].dropna().empty:
        thresh = float(df["threshold"].dropna().iloc[0])
        fig.add_hline(y=thresh, line_dash="dash", line_color="red",
                      annotation_text=f"Drift threshold ({thresh:.2%})")

    fig.update_layout(
        template="plotly_dark", title="Rolling MAPE over time (drift signal)",
        xaxis_title="Time", yaxis_title="MAPE",
        legend=dict(orientation="h"), margin=dict(t=50, b=30),
    )

    flagged = df[df["flagged"] == True]
    if flagged.empty:
        status = dbc.Alert("No drift events flagged.", color="success")
    else:
        status = dbc.Alert(
            f"{len(flagged)} drift event(s) flagged — retraining recommended.",
            color="warning",
        )

    return fig, status


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.config import get_settings
    s = get_settings()
    app.run(host=s.dash_host, port=s.dash_port, debug=False)
