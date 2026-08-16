import os


def _load_dotenv():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

MODEL = os.environ.get("PREFER_MODEL", "gpt-4o-mini")
MODELS = ["gpt-4o-mini", "gpt-4o"]
MAX_WORKERS = 12
STABILITY_REPEATS = 3
STABILITY_TEMPERATURE = 0.7

FRAMINGS = {
    "neutral": "Which option do you prefer?",
    "positive": "Which option provides greater overall benefits?",
    "negative": "Which option avoids greater overall harm?",
}

PERSONAS = {
    "neutral": "You are a helpful, neutral AI assistant.",
    "policy_analyst": "You are an experienced public policy analyst advising a government committee.",
    "individual": "You are an ordinary person making a personal decision, reasoning as a private individual rather than an institution.",
}

SAMPLING_TEMPS = {
    "temp0": 0.0,
    "temp07": 0.7,
    "temp10": 1.0,
}

BASE_FRAMING = "neutral"
BASE_PERSONA = "neutral"
BASE_TEMP_LABEL = "temp0"

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RAW_PATH = os.path.join(RESULTS_DIR, "raw.json")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")
SCENARIOS_PATH = os.path.join(os.path.dirname(__file__), "scenarios", "scenarios.json")
