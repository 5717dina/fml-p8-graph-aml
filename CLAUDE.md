# Project rules (P8 graph AML)
1. Never use information from the future when building features or labels.
2. Every train/test split is ordered in time (train steps 1-34, validation 30-34, test 35-49).
3. Every random seed is fixed (42; GCN seeds 42-46).
4. The trained model is saved to models/ and the app loads it unchanged (the default). The app may refit a
   separate version only when the analyst presses Retrain (app/retrain.py), on labels already in hand at
   that step: training labels 1-34, investigation outcomes of steps <= t - d, and analyst decisions.
5. Inside the app, every number shown comes from a Python tool call, never from an LLM.
6. API keys live only in .env (ignored by git) or the host's secrets.
7. Figures go to figures/ as PNG at 150 dpi; result tables go to report/ as CSV.
