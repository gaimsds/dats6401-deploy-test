# test_server.py — check the server from the outside, the way a client sees it
#
# Start the server first (uvicorn server:app --port 8000), then:
#     python test_server.py
#     python test_server.py http://some-other-address
import sys

import requests

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def check(what, ok):
    print(("PASS  " if ok else "FAIL  ") + what)
    return ok


results = []

r = requests.get(f"{URL}/health", timeout=30)
results.append(check("/health answers", r.status_code == 200))

r = requests.post(f"{URL}/predict", timeout=60, json={
    "texts": ["This movie is good.", "This movie is not good."]})
scores = r.json()["results"]
results.append(check("/predict returns one score per review", len(scores) == 2))
results.append(check("a plain positive review scores above 0.5",
                     scores[0]["p_positive"] > 0.5))
results.append(check("the same review with 'not' scores below 0.5",
                     scores[1]["p_positive"] < 0.5))

r = requests.post(f"{URL}/predict", json={"texts": []}, timeout=30)
results.append(check("an empty list is rejected with 422", r.status_code == 422))

r = requests.post(f"{URL}/predict", json={"texts": ["x" * 6000]}, timeout=30)
results.append(check("a review over the length limit is rejected with 422",
                     r.status_code == 422))

r = requests.post(f"{URL}/explain", timeout=60,
                  json={"text": "It was never boring."})
words = r.json()["words"]
results.append(check("/explain returns one effect per word", len(words) == 4))
strongest = max(words, key=lambda w: abs(w["effect"]))["word"]
results.append(check(f"the word with the largest effect is 'never' "
                     f"(got '{strongest}')", strongest == "never"))

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
