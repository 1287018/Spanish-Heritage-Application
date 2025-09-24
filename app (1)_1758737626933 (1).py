import streamlit as st
import pandas as pd
import numpy as np
from scipy import optimize
import plotly.graph_objects as go
from datetime import datetime

# --- Helper functions for regression & analysis ---

def fit_polynomial(years, values, deg=3):
    """Fit a polynomial of degree deg to data (years, values). Returns poly1d object."""
    x = np.array(years)
    y = np.array(values)
    x0 = x.mean()
    xp = x - x0
    coeffs = np.polyfit(xp, y, deg)
    p = np.poly1d(coeffs)
    return p, x0

def find_extrema(poly, x0, domain_min, domain_max):
    dp = np.polyder(poly)
    ddp = np.polyder(dp)
    crit = np.roots(dp)
    res = []
    for c in crit:
        if np.isreal(c):
            cx = float(c.real)
            real_x = cx + x0
            if real_x >= domain_min and real_x <= domain_max:
                yval = poly(cx)
                second = ddp(cx)
                typ = "max" if second < 0 else "min"
                res.append((real_x, yval, typ))
    return res

def monotonic_intervals(poly, x0, domain_min, domain_max, n_samples=200):
    xs = np.linspace(domain_min, domain_max, n_samples)
    xp = xs - x0
    deriv = np.polyder(poly)
    dervals = deriv(xp)
    intervals = []
    current = "increasing" if dervals[0] > 0 else "decreasing"
    start = xs[0]
    for i in range(1, len(xs)):
        new = "increasing" if dervals[i] > 0 else "decreasing"
        if new != current:
            intervals.append((start, xs[i-1], current))
            start = xs[i]
            current = new
    intervals.append((start, xs[-1], current))
    return intervals

def rate_of_change(poly, x0, year1, year2):
    val1 = poly(year1 - x0)
    val2 = poly(year2 - x0)
    return (val2 - val1) / (year2 - year1)

def extrapolate(poly, x0, year):
    return poly(year - x0)

example_data = {
    "Chile": {1950: 50.1, 1960: 58.2, 1970: 64.5, 1980: 68.7, 1990: 72.4, 2000: 76.1, 2010: 79.4, 2020: 82.0},
    "Uruguay": {1950: 55.0, 1960: 61.5, 1970: 66.3, 1980: 69.8, 1990: 72.9, 2000: 76.4, 2010: 78.7, 2020: 80.5},
    "Panama": {1950: 48.3, 1960: 54.7, 1970: 60.2, 1980: 64.1, 1990: 67.8, 2000: 71.9, 2010: 75.3, 2020: 78.2}
}

COUNTRIES = list(example_data.keys())

CATEGORIES = {"Life Expectancy": example_data}

st.set_page_config(layout="wide")
st.title("Historical Regression & Projection for Latin Countries")

st.sidebar.header("Settings")
category = st.sidebar.selectbox("Select data category", list(CATEGORIES.keys()))
multi_country = st.sidebar.checkbox("Compare multiple countries on same graph")
deg = st.sidebar.slider("Polynomial degree", 3, 7, 3, 1)
year_interval = st.sidebar.slider("Graph tick interval (years)", 1, 10, 5)
predict_year = st.sidebar.number_input("Predict value at year", value=2030, step=1)
extrapolate_years = st.sidebar.number_input("Extrapolate years ahead", value=10, step=1)
rate_change_enable = st.sidebar.checkbox("Compute average rate of change between two years")
if rate_change_enable:
    rc_year1 = st.sidebar.number_input("Year 1", 1900, 2100, 2000)
    rc_year2 = st.sidebar.number_input("Year 2", 1900, 2100, 2010)
printer_friendly = st.sidebar.checkbox("Printer-friendly view")

if not multi_country:
    country = st.selectbox("Select country", COUNTRIES)
    countries_to_plot = [country]
else:
    countries_to_plot = st.multiselect("Select countries", COUNTRIES, default=COUNTRIES[:2])
    if len(countries_to_plot) == 0:
        st.error("Please select at least one country.")
        st.stop()

data_for_category = CATEGORIES[category]
df = pd.DataFrame({c: data_for_category[c] for c in countries_to_plot})
df = df.T
df = df.stack().reset_index()
df.columns = ["Country", "Year", "Value"]
df = df.pivot(index="Year", columns="Country", values="Value")
df = df.sort_index()

st.write("### Raw data (editable)")
edited = st.experimental_data_editor(df, num_rows="dynamic")
edited = edited.copy().sort_index()
ydata = {c: edited[c].dropna() for c in countries_to_plot}

fig = go.Figure()
analysis_text = []

for c in countries_to_plot:
    series = ydata[c]
    years = list(series.index.astype(int))
    vals = list(series.values.astype(float))
    if len(years) < deg + 1:
        st.warning(f"Not enough data points for {c} to fit degree {deg}.")
        continue
    p, shift = fit_polynomial(years, vals, deg=deg)
    domain_min, domain_max = min(years), max(years)
    xs = np.arange(domain_min, domain_max + 1, 1)
    ys = [p(x - shift) for x in xs]
    fig.add_trace(go.Scatter(x=years, y=vals, mode="markers", name=f"{c} data"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"{c} fit (deg {deg})"))
    if extrapolate_years > 0:
        ext_xs = np.arange(domain_max + 1, domain_max + extrapolate_years + 1, 1)
        ext_ys = [p(x - shift) for x in ext_xs]
        fig.add_trace(go.Scatter(x=ext_xs, y=ext_ys, mode="lines", name=f"{c} extrapolate",
                                 line=dict(dash="dash", color="red")))
    coeffs = p.coefficients
    eq = " + ".join([f"{coeff:.3e}·x^{len(coeffs)-1-i}" for i, coeff in enumerate(coeffs)])
    eq = eq.replace("·x^0", "")
    analysis_text.append(f"**{c}**: y = {eq}")
    extrema = find_extrema(p, shift, domain_min, domain_max)
    for (xr, yr, typ) in extrema:
        analysis_text.append(f"- Local {typ} for {c} at year ≈ {xr:.1f}, value ≈ {yr:.2f}")
    intervals = monotonic_intervals(p, shift, domain_min, domain_max)
    s_intervals = "; ".join([f"{start:.1f}–{end:.1f} ({dirn})" for (start, end, dirn) in intervals])
    analysis_text.append(f"- For {c}, monotonic: {s_intervals}")
    dd = np.polyder(np.polyder(p))
    xs_dense = np.linspace(domain_min, domain_max, 200)
    dd_vals = [abs(dd(x - shift)) for x in xs_dense]
    idx = np.argmax(dd_vals)
    xf = xs_dense[idx]
    analysis_text.append(f"- {c} fastest change ≈ {xf:.1f}")
    pred = extrapolate(p, shift, predict_year)
    analysis_text.append(f"- Extrapolated {c} in {predict_year}: {pred:.2f}")
    if rate_change_enable:
        roc = rate_of_change(p, shift, rc_year1, rc_year2)
        analysis_text.append(f"- Average rate change {c} {rc_year1}-{rc_year2}: {roc:.3f}")

fig.update_layout(title=f"{category} with polynomial fits",
                  xaxis_title="Year", yaxis_title=category,
                  xaxis=dict(tick0=min(df.index), dtick=year_interval))
st.plotly_chart(fig, use_container_width=True)

st.write("### Analysis / Interpretation")
for line in analysis_text:
    st.write(line)

if printer_friendly:
    st.markdown("---")
    st.subheader("Printer‑friendly summary")
    st.write("Category:", category)
    st.write("Polynomial degree:", deg)
    st.write("Data used:")
    st.write(edited)
    st.write("Analysis:")
    for line in analysis_text:
        st.write(line)
