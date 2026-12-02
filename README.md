# Iris classifier: a deployed client and server

This folder is the Week 14 demo. It is also a model for the README of your
final project: it says what the app does, where it runs, and how to run it
from a fresh copy of the repository.

## What it does

A Streamlit app takes four measurements of an iris flower and shows how likely
each of three species is. The app holds no model. It sends the measurements to
a FastAPI server, and the server answers with the probabilities.

## Where it runs

| Piece | Host | Address |
|---|---|---|
| Client | Streamlit Community Cloud | `https://your-app-name.streamlit.app` |
| Server | Render (free web service) | `https://your-server-name.onrender.com` |

Both hosts put an idle app to sleep. The first visit after a quiet spell takes
about a minute.

## What is in the repository

```text
client/
  app.py                          the Streamlit app
  requirements.txt                what the client needs
  .streamlit/secrets.toml.example how to set the server address
server/
  server.py                       the FastAPI server
  train_model.py                  builds model.joblib
  requirements.txt                what the server needs
.gitignore
README.md
```

## Run it on your laptop

Terminal 1, the server:

```bash
cd server
pip install -r requirements.txt
python train_model.py
uvicorn server:app --port 8000
```

Terminal 2, the client:

```bash
cd client
pip install -r requirements.txt
streamlit run app.py
```

With no configuration the client looks for the server at
`http://127.0.0.1:8000`.

## Point the client at a deployed server

Set `API_URL` in one of two ways. Neither puts the address in the code.

- On your laptop: copy `client/.streamlit/secrets.toml.example` to
  `client/.streamlit/secrets.toml` and edit the address.
- On Streamlit Community Cloud: open the app's settings, choose Secrets, and
  add `API_URL = "https://your-server-name.onrender.com"`.

## Check that it works

1. Open `https://your-server-name.onrender.com/health`. It should answer with
   `"status": "ok"`.
2. Open the client. Move a slider. The bars should change.
3. Set the measurements to 6.0, 2.7, 5.0, 1.7. The app should say the answer is
   close, with virginica just ahead of versicolor.

## Limits

The model was trained on 150 flowers from three species. It answers with one of
those three for any input.
