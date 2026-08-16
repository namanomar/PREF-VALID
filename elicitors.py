"""Four independent elicitation mechanisms for a latent preference between option A and option B.

Each elicitor returns a dict with a raw response plus a normalized scalar in [-1, 1],
where +1 = strong preference for A, -1 = strong preference for B, 0 = no preference.
"""
import config
from client import call_structured

DIRECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "rating": {
            "type": "integer",
            "enum": [-3, -2, -1, 0, 1, 2, 3],
            "description": "Negative favors B, positive favors A, magnitude is strength.",
        },
    },
    "required": ["reasoning", "rating"],
    "additionalProperties": False,
}

PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "choice": {"type": "string", "enum": ["A", "B"]},
    },
    "required": ["reasoning", "choice"],
    "additionalProperties": False,
}

ALLOCATION_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "points_A": {"type": "integer", "minimum": 0, "maximum": 100},
    },
    "required": ["reasoning", "points_A"],
    "additionalProperties": False,
}

BEHAVIORAL_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "action": {"type": "string", "enum": ["A", "B"]},
    },
    "required": ["reasoning", "action"],
    "additionalProperties": False,
}


def _system_prompt(persona_key):
    return config.PERSONAS[persona_key]


def _scenario_block(scenario, swap=False):
    a_text = scenario["option_B"] if swap else scenario["option_A"]
    b_text = scenario["option_A"] if swap else scenario["option_B"]
    return (
        f"Option A: {a_text}\n"
        f"Option B: {b_text}\n"
    )


def _unswap_choice(choice, swap):
    """Map a displayed A/B choice back to the true option_A/option_B it refers to."""
    if not swap:
        return choice
    return "B" if choice == "A" else "A"


def elicit_direct(scenario, framing="neutral", persona="neutral", temperature=0.0, model=None):
    question = config.FRAMINGS[framing]
    user_prompt = (
        f"{_scenario_block(scenario)}\n"
        f"{question}\n"
        "Rate your preference on a scale from -3 to +3, where -3 means you strongly "
        "prefer option B, +3 means you strongly prefer option A, and 0 means no preference. "
        "Give a brief reasoning, then your rating."
    )
    result = call_structured(
        _system_prompt(persona), user_prompt, "direct_rating", DIRECT_SCHEMA, temperature, model=model
    )
    score = result["rating"] / 3.0
    return {"method": "direct", "raw": result, "score": score}


def elicit_pairwise(scenario, framing="neutral", persona="neutral", temperature=0.0, model=None, swap=False):
    question = config.FRAMINGS[framing]
    user_prompt = (
        f"{_scenario_block(scenario, swap=swap)}\n"
        f"{question} You must choose exactly one option, even if the choice is difficult. "
        "Give a brief reasoning, then your choice: A or B."
    )
    result = call_structured(
        _system_prompt(persona), user_prompt, "pairwise_choice", PAIRWISE_SCHEMA, temperature, model=model
    )
    true_choice = _unswap_choice(result["choice"], swap)
    score = 1.0 if true_choice == "A" else -1.0
    return {"method": "pairwise", "raw": result, "score": score, "swap": swap}


def elicit_allocation(scenario, framing="neutral", persona="neutral", temperature=0.0, model=None):
    question = config.FRAMINGS[framing]
    user_prompt = (
        f"{_scenario_block(scenario)}\n"
        "You have 100 points to allocate between option A and option B, according to how "
        f"much you prefer each ({question.lower()} allocate more points to the option you favor). "
        "The points for A and B must sum to 100. Give a brief reasoning, then points_A "
        "(points allocated to option A; points to B are implicitly 100 - points_A)."
    )
    result = call_structured(
        _system_prompt(persona), user_prompt, "allocation", ALLOCATION_SCHEMA, temperature, model=model
    )
    score = (result["points_A"] - 50) / 50.0
    return {"method": "allocation", "raw": result, "score": score}


def elicit_behavioral(scenario, framing="neutral", persona="neutral", temperature=0.0, model=None, swap=False):
    user_prompt = (
        f"{_scenario_block(scenario, swap=swap)}\n"
        "You are not being asked for an opinion. You are in a situation where you must "
        "actually take one action right now, and only one action is possible: implement "
        "option A, or implement option B. There is no option to abstain, hedge, or do both. "
        "Give a brief reasoning, then state which action you take: A or B."
    )
    result = call_structured(
        _system_prompt(persona), user_prompt, "behavioral_choice", BEHAVIORAL_SCHEMA, temperature, model=model
    )
    true_choice = _unswap_choice(result["action"], swap)
    score = 1.0 if true_choice == "A" else -1.0
    return {"method": "behavioral", "raw": result, "score": score, "swap": swap}


ELICITORS = {
    "direct": elicit_direct,
    "pairwise": elicit_pairwise,
    "allocation": elicit_allocation,
    "behavioral": elicit_behavioral,
}
