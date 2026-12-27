# World Cup 2026 simulator

[Streamlit demo](https://wor1dcup.streamlit.app/) · [Simulation code](app.py)

Compare scorelines and explore how often teams advance under different assumptions. The hosted app can sleep between visits. Live feeds and chat depend on provider access.

## From match ratings to a tournament

- The scoring model combines attacking and defensive strengths, scoring averages and an advantage adjustment to estimate expected goals for each side.
- A score matrix combines independent Poisson distributions. The displayed grid truncates high scores. The match simulation helper samples goal counts directly, with 10,000 Monte Carlo draws by default.
- Repeated group and knockout simulations produce advancement frequencies. They are conditional on model inputs and bracket assumptions. Independent goal counts miss tactical interactions between teams.

## What XGBoost learns

The training routine generates 80,000 synthetic examples using seed 42. It samples team strengths, calculates goal rates and draws Poisson scores to label home wins, draws and away wins. Features include the rates, strength differences and derived Poisson probabilities. A stratified split holds out 20% of those examples.

Evaluation on this split measures how closely the classifier reproduces the simulator. It cannot establish predictive accuracy on future matches. The baseline and model share inputs and assumptions.

Gemini provides conversational analysis from app context. Responses may be wrong. The chat does not establish observed match results.

## Run locally

Use Python 3.12 and a writable checkout.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Create a local `.streamlit/secrets.toml` before launching so the secrets accessor has a file to read.

    FOOTBALL_API_KEY = ""
    GEMINI_API_KEY = ""

Set the first key for API-Football feeds and the second for Gemini chat. Empty keys leave provider-dependent views unavailable. Never commit populated secrets or submit confidential data to chat.

    python -m streamlit run app.py

Initial model training can take time. Only load a trusted locally generated `wc_ml_model.pkl`. Unpinned dependencies, live inputs, provider quotas and unseeded simulation draws limit repeatability.
