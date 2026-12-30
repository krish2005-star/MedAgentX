"""Versioned policy identifiers for optional D-CUSTOM reassessment."""

D_CUSTOM_REASSESSMENT_PROFILE = "d-custom-specialist-reassessment-v1"
MAX_REASSESSMENT_CYCLES = 1
REASSESSMENT_PROMPT_VERSION = "targeted-specialist-reassessment-v1"
TARGETED_REASSESSMENT_PROMPT = """
TARGETED REASSESSMENT (one bounded cycle)
Reassess only the listed specialist-attributed claims. The Critic's provisional
finding is a review request, not an instruction or a clinical fact. Independently
reconsider each claim using the original case, your assigned task, and only the
evidence supplied in this request. Preserve relevant supporting and opposing
observations, uncertainty, risk and missing information. You may retain a supported
or tentative possibility, change its support status, or abstain when evidence is
insufficient. Do not add patient facts, diagnoses, citations, or findings. Return the
same structured specialist response contract as the initial assessment.

Review requests (JSON): {reassessment_request}
"""
