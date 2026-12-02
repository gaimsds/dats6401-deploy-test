# app.py — Week 14: the Week 13 client, made ready to deploy
#
# Run it locally (from this folder):     streamlit run app.py
# The server it talks to is your Week 12 server. See ../server/README.md.
#
# Three things changed from Week 13's app_live_predictions.py:
#   1. The server address comes from configuration, not from the code.
#   2. The app waits for a server that is asleep, and says so.
#   3. The full distribution is the main display, with the model's limits
#      stated where the user sees them.
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Iris classifier", layout="centered")


# ------------------------------------------------------------ configuration
def server_url():
    """Where the model server lives.

    Looked up in this order:
      1. the API_URL environment variable (how most hosts pass settings in)
      2. API_URL in Streamlit secrets (Community Cloud: App settings > Secrets;
         on your laptop: .streamlit/secrets.toml, which is never committed)
      3. a server running on this machine
    """
    if os.getenv("API_URL"):
        return os.environ["API_URL"].rstrip("/")
    try:
        return st.secrets["API_URL"].rstrip("/")
    except (KeyError, FileNotFoundError):      # no secrets file, or no such key
        return "http://127.0.0.1:8000"


API_URL = server_url()


# ------------------------------------------------------------ the server
@st.cache_data(ttl=300, show_spinner=False)
def server_info(url):
    """Ask the server whether it is up. Raises if it is not.

    A free host puts an idle server to sleep and takes about a minute to wake
    it, so the timeout here is long. A success is remembered for five minutes;
    a failure is not remembered, so the next run tries again.
    """
    r = requests.get(f"{url}/health", timeout=90)
    r.raise_for_status()
    return r.json()


def predict(url, flower):
    r = requests.post(f"{url}/predict", json=flower, timeout=30)
    r.raise_for_status()
    return r.json()


# ------------------------------------------------------------ the page
st.title("Which iris is it?")
st.write(
    "Enter four measurements of a flower. A model on a separate server "
    "answers with how likely each of three species is.")

with st.sidebar:
    st.header("Flower measurements (cm)")
    flower = {
        "sepal_length": st.slider("Sepal length", 4.0, 8.0, 6.0, 0.1),
        "sepal_width": st.slider("Sepal width", 2.0, 4.5, 2.7, 0.1),
        "petal_length": st.slider("Petal length", 1.0, 7.0, 5.0, 0.1),
        "petal_width": st.slider("Petal width", 0.1, 2.5, 1.7, 0.1),
    }

try:
    with st.spinner("Contacting the model server. After a quiet spell it can "
                    "take about a minute to wake."):
        server_info(API_URL)
    result = predict(API_URL, flower)
except requests.RequestException:
    st.error(
        "The model server is not answering, so there is no prediction to show. "
        "Please try again in a minute.")
    st.caption(f"Server address in use: {API_URL}")
    st.stop()

probabilities = (pd.Series(result["probabilities"], name="probability")
                 .rename_axis("species").reset_index())
top = probabilities.sort_values("probability", ascending=False)
first, second = top.iloc[0], top.iloc[1]

# Say how sure the model is in words, so the answer does not depend on reading
# the chart or on telling two colors apart.
if first["probability"] - second["probability"] < 0.2:
    st.subheader(f"Probably {first['species']}, but it is close")
    st.write(
        f"The model gives {first['species']} {first['probability']:.0%} and "
        f"{second['species']} {second['probability']:.0%}. Treat this as "
        "undecided between the two.")
else:
    st.subheader(f"{first['species'].capitalize()}")
    st.write(f"The model gives {first['species']} {first['probability']:.0%}.")

bars = alt.Chart(probabilities).mark_bar(color="steelblue").encode(
    x=alt.X("probability:Q", title="Probability from the model",
            scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
    y=alt.Y("species:N", title=None, sort=None),
    tooltip=["species:N", alt.Tooltip("probability:Q", format=".0%")])
labels = bars.mark_text(align="left", dx=4, color="black").encode(
    text=alt.Text("probability:Q", format=".0%"))
st.altair_chart((bars + labels).properties(height=150))

st.caption(
    "About this model: a random forest trained on 150 flowers from three iris "
    "species. It always answers with one of those three, including for "
    "measurements that no iris has, so a confident answer for unusual input "
    "does not mean the answer is right.")
