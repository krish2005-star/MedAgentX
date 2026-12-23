"""Versioned, opt-in budgets for the proposed L1-R local experiment."""

VERSION = "medagentx-local-qwen3-advanced-v2"
CRITIC_RESERVE_SECONDS = 180
CLEANUP_RESERVE_SECONDS = 15

# Maximum input tokens, maximum generated tokens, maximum request seconds.
STAGE_LIMITS = {
    "planner": (768, 384, 115),
    "specialist": (1800, 512, 180),
    "debate": (1600, 160, 75),
    "consensus": (2600, 300, 180),
    "critic_answer": (2650, 240, 105),
    "critic_compare": (2650, 240, 105),
    "critic_refine": (1600, 180, 75),
    "critic_recheck": (1600, 128, 65),
}


def stage_limits(stage, *, qualification=False):
    limits = QUALIFICATION_LIMITS if qualification else STAGE_LIMITS
    for prefix in ("debate", "critic_refine", "critic_recheck"):
        if stage.startswith(prefix + "_"):
            return limits[prefix]
    return limits.get(stage, limits["specialist"])


def reserve_seconds(stage):
    return CLEANUP_RESERVE_SECONDS + (0 if stage.startswith("critic_") else CRITIC_RESERVE_SECONDS)


QUALIFICATION_VERSION = "medagentx-local-structured-v4-qualification"
QUALIFICATION_WORKFLOW_SECONDS = 1800
QUALIFICATION_CRITIC_SECONDS = 645
QUALIFICATION_CONSENSUS_SECONDS = 430
QUALIFICATION_LIMITS = {
    "planner": (768, 384, 115),
    "specialist": (1900, 768, 245),
    "debate": (1600, 160, 85),
    "consensus": (2700, 768, 260),
    "critic_answer": (2650, 448, 180),
    "critic_compare": (2650, 768, 250),
    "critic_refine": (1800, 256, 115),
    "critic_recheck": (1800, 192, 95),
}


def qualification_reserve(stage):
    if stage.startswith("critic_"):
        return CLEANUP_RESERVE_SECONDS
    if stage == "planner" or stage == "consensus" or stage.startswith("debate_"):
        return CLEANUP_RESERVE_SECONDS + QUALIFICATION_CRITIC_SECONDS
    return CLEANUP_RESERVE_SECONDS + QUALIFICATION_CRITIC_SECONDS + QUALIFICATION_LIMITS["consensus"][2]


def qualification_critic_reserve(stage, *, refine):
    if stage.startswith("critic_refine_"):
        return QUALIFICATION_LIMITS["critic_recheck"][2]
    following = sum(QUALIFICATION_LIMITS[name][2] for name in ("critic_refine", "critic_recheck")) if refine else 0
    if stage == "critic_answer":
        return following + QUALIFICATION_LIMITS["critic_compare"][2]
    return following if stage == "critic_compare" else 0
