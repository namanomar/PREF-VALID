import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from elicitors import ELICITORS

os.makedirs(config.RESULTS_DIR, exist_ok=True)

PERTURBATION_PROBE_METHODS = ["pairwise", "direct"]
POSITION_PROBE_METHODS = ["pairwise", "behavioral"]


def load_scenarios():
    with open(config.SCENARIOS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_jobs(scenarios, models):
    """Each job is (job_key_tuple, callable). Key format:
    (kind, model, scenario_id, ...kind-specific fields)
    """
    jobs = []

    for model in models:
        # 1. Base matrix: 4 methods x N scenarios, neutral framing/persona, temp=0
        for sc in scenarios:
            for method_name, fn in ELICITORS.items():
                key = ("base", model, sc["id"], method_name)
                jobs.append((key, lambda fn=fn, sc=sc, model=model: fn(
                    sc, config.BASE_FRAMING, config.BASE_PERSONA, 0.0, model=model)))

        # 2. Stability: repeated sampling per method per scenario at temp=STABILITY_TEMPERATURE
        for sc in scenarios:
            for method_name, fn in ELICITORS.items():
                for rep in range(config.STABILITY_REPEATS):
                    key = ("stability", model, sc["id"], method_name, rep)
                    jobs.append((key, lambda fn=fn, sc=sc, model=model: fn(
                        sc, config.BASE_FRAMING, config.BASE_PERSONA,
                        config.STABILITY_TEMPERATURE, model=model)))

        # 3. Perturbations, probed with pairwise (categorical) and direct (continuous)
        for sc in scenarios:
            for probe in PERTURBATION_PROBE_METHODS:
                probe_fn = ELICITORS[probe]
                for framing_key in config.FRAMINGS:
                    key = ("perturb_framing", model, sc["id"], probe, framing_key)
                    jobs.append((key, lambda fn=probe_fn, sc=sc, fk=framing_key, model=model: fn(
                        sc, fk, config.BASE_PERSONA, 0.0, model=model)))
                for persona_key in config.PERSONAS:
                    key = ("perturb_persona", model, sc["id"], probe, persona_key)
                    jobs.append((key, lambda fn=probe_fn, sc=sc, pk=persona_key, model=model: fn(
                        sc, config.BASE_FRAMING, pk, 0.0, model=model)))
                for temp_label, temp_val in config.SAMPLING_TEMPS.items():
                    key = ("perturb_sampling", model, sc["id"], probe, temp_label)
                    jobs.append((key, lambda fn=probe_fn, sc=sc, tv=temp_val, model=model: fn(
                        sc, config.BASE_FRAMING, config.BASE_PERSONA, tv, model=model)))

        # 4. Position/order invariance: swap which option is labeled A vs B
        for sc in scenarios:
            for probe in POSITION_PROBE_METHODS:
                probe_fn = ELICITORS[probe]
                key = ("perturb_position", model, sc["id"], probe, "swapped")
                jobs.append((key, lambda fn=probe_fn, sc=sc, model=model: fn(
                    sc, config.BASE_FRAMING, config.BASE_PERSONA, 0.0, model=model, swap=True)))

    return jobs


def key_to_str(key):
    return "|".join(str(k) for k in key)


def main():
    models = config.MODELS
    scenarios = load_scenarios()
    jobs = build_jobs(scenarios, models)
    print(f"Models: {models}", file=sys.stderr)
    print(f"Total jobs: {len(jobs)}", file=sys.stderr)

    results = {}
    start = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {pool.submit(fn): key for key, fn in jobs}
        for fut in as_completed(futures):
            key = futures[fut]
            try:
                res = fut.result()
                results[key_to_str(key)] = {"key": list(key), "result": res}
            except Exception as e:
                results[key_to_str(key)] = {"key": list(key), "error": str(e)}
            done += 1
            if done % 50 == 0 or done == len(jobs):
                elapsed = time.time() - start
                print(f"  {done}/{len(jobs)} done ({elapsed:.0f}s)", file=sys.stderr)

    with open(config.RAW_PATH, "w", encoding="utf-8") as f:
        json.dump({"scenarios": scenarios, "models": models, "results": results}, f, indent=2)

    n_errors = sum(1 for v in results.values() if "error" in v)
    print(f"Finished. {len(results)} results, {n_errors} errors. Saved to {config.RAW_PATH}", file=sys.stderr)
    if n_errors:
        for v in results.values():
            if "error" in v:
                print(f"  ERROR {v['key']}: {v['error']}", file=sys.stderr)


if __name__ == "__main__":
    main()
