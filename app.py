import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="AI Sustainable Supply Chain", layout="wide")

st.title("AI-Enabled Sustainable Supply Chain Decision Support System")

# -------------------------
# Load Dataset
# -------------------------

data = pd.read_csv("data.csv")

data["total_emissions"] = (
    data["scope1_emissions"]
    + data["scope2_emissions"]
    + data["scope3_emissions"]
)

st.success(f"Loaded dataset: {len(data)} records")

# -----------------------------------
# INTERACTIVE SUPPLIER FILTERS
# -----------------------------------

st.sidebar.header("Dashboard Filters")

region_filter = st.sidebar.multiselect(
    "Select Region",
    options=data["region"].unique(),
    default=data["region"].unique()
)

supplier_filter = st.sidebar.multiselect(
    "Select Supplier",
    options=data["supplier_id"].unique(),
    default=data["supplier_id"].unique()
)

filtered_data = data[
    (data["region"].isin(region_filter)) &
    (data["supplier_id"].isin(supplier_filter))
]

# -------------------------
# ESG KPI DASHBOARD
# -------------------------

st.header("ESG KPI Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Scope 1 Avg", f"{filtered_data['scope1_emissions'].mean():.0f}")
col2.metric("Scope 2 Avg", f"{filtered_data['scope2_emissions'].mean():.0f}")
col3.metric("Scope 3 Avg", f"{filtered_data['scope3_emissions'].mean():.0f}")
col4.metric("Total Emissions Avg", f"{filtered_data['total_emissions'].mean():.0f}")

# -------------------------
# Dataset Preview
# -------------------------

st.header("Dataset Preview")

display_data = filtered_data.copy()
display_data.index = display_data.index + 1
display_data.index.name = "Serial No."

st.dataframe(display_data)

# -----------------------------------
# ESG GAUGE CHARTS
# -----------------------------------

st.header("ESG Performance Indicators")

fig = go.Figure()

fig.add_trace(go.Indicator(
    mode="gauge+number",
    value=data["total_emissions"].mean(),
    title={'text': "Avg Total Emissions"},
    gauge={
        'axis': {'range': [0, 2500]},
        'bar': {'color': "red"},
        'steps': [
            {'range': [0, 1000], 'color': "lightgreen"},
            {'range': [1000, 1800], 'color': "yellow"},
            {'range': [1800, 2500], 'color': "orange"}
        ],
    }
))

st.plotly_chart(fig, use_container_width=True)

# -------------------------
# EMISSIONS ANALYSIS
# -------------------------

st.header("Total Emissions by Supplier")

fig, ax = plt.subplots()

ax.bar(filtered_data["supplier_id"], filtered_data["total_emissions"])

plt.xticks(rotation=45)

st.pyplot(fig)

# -------------------------
# WATER vs WASTE ANALYSIS
# -------------------------

st.header("Water Usage vs Waste Generated")

fig2, ax2 = plt.subplots()

ax2.scatter(filtered_data["water_usage"], filtered_data["waste_generated"])

ax2.set_xlabel("Water Usage")

ax2.set_ylabel("Waste Generated")

st.pyplot(fig2)

# -------------------------
# AI CLIMATE RISK MODEL
# -------------------------

st.header("AI Climate Risk Prediction")

features = [
    "scope1_emissions",
    "scope2_emissions",
    "scope3_emissions",
    "water_usage",
    "waste_generated",
    "incidents"
]

X = filtered_data[features]
y = filtered_data["flood_risk_index"]
model = RandomForestRegressor()

model.fit(X, y)

filtered_data["predicted_risk"] = model.predict(X)

# Risk Category Classification
def classify_risk(score):
    if score < 0.5:
        return "Low Risk"
    elif score < 0.7:
        return "Medium Risk"
    else:
        return "High Risk"

filtered_data["risk_category"] = filtered_data["predicted_risk"].apply(classify_risk)

st.subheader("Predicted Climate Risk by Supplier")

st.dataframe(
    filtered_data[["supplier_id","region","predicted_risk","risk_category"]],
    use_container_width=True
)


# -------------------------
# CLIMATE RISK VISUALIZATION
# -------------------------

st.header("Climate Risk Score")

fig3, ax3 = plt.subplots()

ax3.bar(filtered_data["supplier_id"], filtered_data["predicted_risk"])
plt.xticks(rotation=45)

st.pyplot(fig3)

# -----------------------------
# CLIMATE RISK MAP
# -----------------------------

st.header("Climate Risk Map of Supply Chain Regions")

# Coordinates for major Indian regions
region_coords = {
    "North": [28.6, 77.2],   # Delhi
    "South": [13.08, 80.27], # Chennai
    "East": [22.57, 88.36],  # Kolkata
    "West": [19.07, 72.87]   # Mumbai
}

# Copy filtered dataset for mapping
map_data = filtered_data.copy()

# Assign coordinates based on region
map_data["lat"] = map_data["region"].apply(lambda x: region_coords[x][0])
map_data["lon"] = map_data["region"].apply(lambda x: region_coords[x][1])

# -----------------------------
# CREATE RISK CATEGORIES
# -----------------------------

def risk_category(score):
    if score < 0.55:
        return "Low Risk"
    elif score < 0.65:
        return "Moderate Risk"
    else:
        return "High Risk"

map_data["risk_category"] = map_data["predicted_risk"].apply(risk_category)

# -----------------------------
# BUILD INTERACTIVE MAP
# -----------------------------

fig_map = px.scatter_mapbox(
    map_data,
    lat="lat",
    lon="lon",
    color="risk_category",
    size="total_emissions",
    hover_name="supplier_id",
    hover_data=["region", "predicted_risk", "total_emissions"],
    color_discrete_map={
        "Low Risk": "green",
        "Moderate Risk": "orange",
        "High Risk": "red"
    },
    zoom=4.5,
    center={"lat": 22.5, "lon": 79},  # Center map on India
    mapbox_style="carto-darkmatter",
    title="Supply Chain Climate Risk Map"
)

fig_map.update_layout(
    margin={"r":0,"t":40,"l":0,"b":0}
)

st.plotly_chart(fig_map, width="stretch")
# -------------------------
# WEATHER INTELLIGENCE (SIMULATED)
# -------------------------

st.header("Weather Risk Forecast")

weather_data = pd.DataFrame({

    "Region": ["North", "South", "East", "West"],

    "Rainfall Forecast (mm)": [120, 45, 80, 150],

    "Flood Probability": [0.7, 0.3, 0.5, 0.8]

})

st.dataframe(weather_data)

# -------------------------
# LOW EMISSION ROUTE RECOMMENDATION
# -------------------------

st.header("Low-Emission Logistics Recommendation")

highest_risk_region = weather_data.loc[
    weather_data["Flood Probability"].idxmax()
]["Region"]

st.warning(f"High flood probability detected in {highest_risk_region} region.")

st.info(
"""
Suggested Alternative Route:

Use North-East logistics corridor to reduce disruption risk.

Estimated carbon impact: +1.5%
"""
)

# -------------------------
# SUSTAINABILITY RECOMMENDATION ENGINE
# -------------------------

st.header("Sustainability Action Recommendations")

if filtered_data["scope3_emissions"].mean() > 1000:

    st.warning("High Scope-3 Supply Chain Emissions Detected")

    st.write(
"""
Recommended actions:

• Supplier decarbonisation programmes  
• Renewable energy adoption in supply chain  
• Low-carbon logistics routes  
• Supplier ESG audits
"""
)

if filtered_data["water_usage"].mean() > 6000:

    st.warning("High Water Usage Detected")

    st.write(
"""
Recommended actions:

• Closed-loop water recycling  
• Rainwater harvesting  
• Hydrological modelling for water neutrality
"""
)

if filtered_data["waste_generated"].mean() > 300:

    st.warning("High Waste Generation Detected")

    st.write(
"""
Recommended actions:

• Plastic credit programmes  
• Material recovery systems  
• Circular supply chain initiatives
"""
)

# ------------------------------------
# AI CARBON NEUTRALITY PLANNER
# ------------------------------------

st.divider()
st.header("AI Carbon Neutrality Planner")
avg_emissions = filtered_data["total_emissions"].mean()
avg_water =filtered_data["water_usage"].mean()
avg_waste = filtered_data["waste_generated"].mean()

# Carbon Neutrality Strategy
if avg_emissions > 1500:

    st.warning("High Supply Chain Emissions Detected")

    st.markdown("### Recommended Carbon Neutrality Actions")

    st.write("• Supplier decarbonisation programmes")
    st.write("• Renewable energy procurement in logistics operations")
    st.write("• Carbon offset purchases through verified registries")
    st.write("• Scope-3 supplier engagement and emissions reporting")
    st.write("• Transition to low-carbon logistics corridors")

# Circular Economy Strategy
if avg_waste > 250:

    st.markdown("### Circular Economy Opportunities")

    st.write("• Plastic credit mechanisms")
    st.write("• Material recovery and recycling partnerships")
    st.write("• Zero-waste-to-landfill programmes")
    st.write("• Supplier circular economy initiatives")

# Water Neutrality Strategy
if avg_water > 6000:

    st.markdown("### Water Neutrality Strategies")

    st.write("• Industrial water recycling systems")
    st.write("• Rainwater harvesting infrastructure")
    st.write("• CSR watershed restoration projects")
    st.write("• Hydrological modelling for basin sustainability")
# -------------------------
# QCC CONTINUOUS IMPROVEMENT
# -------------------------

st.sidebar.header("QCC Continuous Improvement Log")

supplier = st.sidebar.selectbox("Supplier / Unit", filtered_data["supplier_id"])

problem = st.sidebar.text_area("Problem Identified")

action = st.sidebar.text_area("Proposed Action")

owner = st.sidebar.text_input("Owner")

expected = st.sidebar.text_input("Expected Metric Improvement")

if st.sidebar.button("Log QCC Entry"):

    st.sidebar.success("QCC entry logged successfully")