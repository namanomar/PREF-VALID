import hashlib
import json
import os
import threading
import time

from openai import OpenAI

import config

_client = None
_client_lock = threading.Lock()
_cache_lock = threading.Lock()

CACHE_PATH = os.path.join(config.RESULTS_DIR, "cache.json")
os.makedirs(config.RESULTS_DIR, exist_ok=True)


def _get_client():
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = OpenAI()
    return _client


def _load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    os.replace(tmp, CACHE_PATH)


_cache = _load_cache()


def _cache_key(model, system_prompt, user_prompt, temperature, schema_name):
    raw = json.dumps(
        {"model": model, "system": system_prompt, "user": user_prompt,
         "temperature": temperature, "schema": schema_name},
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def call_structured(system_prompt, user_prompt, schema_name, json_schema, temperature=0.0,
                     retries=4, model=None):
    model = model or config.MODEL
    key = _cache_key(model, system_prompt, user_prompt, temperature, schema_name)
    with _cache_lock:
        if key in _cache:
            return _cache[key]

    client = _get_client()
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": json_schema,
                        "strict": True,
                    },
                },
            )
            content = resp.choices[0].message.content
            parsed = json.loads(content)
            with _cache_lock:
                _cache[key] = parsed
                _save_cache(_cache)
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"OpenAI call failed after {retries} attempts: {last_err}")
