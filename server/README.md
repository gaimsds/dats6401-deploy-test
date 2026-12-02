# The server

This folder holds your Week 12 model server. Copy three files into it:

| File | From | Note |
|---|---|---|
| `server.py` | your completed `server_skeleton.py` from Week 12 | rename it to `server.py` |
| `train_model.py` | Week 12 | unchanged |
| `requirements.txt` | Week 12 | unchanged; it pins scikit-learn |

Do not copy `model.joblib`. The host builds it by running `train_model.py`.

## Run it on your laptop

```bash
pip install -r requirements.txt
python train_model.py
uvicorn server:app --port 8000
```

Then open <http://127.0.0.1:8000/docs>.

## Run it on Render

Create a **Web Service** from your GitHub repository and set:

| Setting | Value |
|---|---|
| Root Directory | `server` |
| Build Command | `pip install -r requirements.txt && python train_model.py` |
| Start Command | `uvicorn server:app --host 0.0.0.0 --port $PORT` |
| Instance Type | Free |

Two parts of the start command matter:

- `--host 0.0.0.0` lets the server accept requests from outside its own machine.
  The default, `127.0.0.1`, accepts only requests that start on that machine.
- `--port $PORT` uses the port the host assigns. The host decides it, so the
  number cannot be written into the command.

When the build finishes, Render shows the public address. Check it by opening
`https://your-server-name.onrender.com/health`.

A free service sleeps after 15 minutes without requests and takes about a
minute to wake. The client in `../client` waits for it.
