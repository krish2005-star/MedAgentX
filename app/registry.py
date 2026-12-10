SPECIALIST_REGISTRY = {
    "Cardiology": "Heart and cardiovascular conditions",
    "Neurology": "Brain, nervous system, and neurological conditions",
    "Pulmonology": "Lungs and respiratory conditions",
    "Gastroenterology": "Digestive system and gastrointestinal conditions",
    "GeneralMedicine": "General medical assessment and multi-system conditions",
}

_ALIASES = {
    "Cardiology": ("Cardiology Specialist", "Cardiologist"),
    "Neurology": ("Neurology Specialist", "Neurologist"),
    "Pulmonology": ("Pulmonology Specialist", "Pulmonology Specialist Agent", "Pulmonologist"),
    "Gastroenterology": ("Gastroenterology Specialist", "Gastroenterologist"),
    "GeneralMedicine": ("General Medicine", "General Medicine Specialist"),
}


def _alias_key(name: str) -> str:
    return " ".join(name.split()).casefold()


_NAMES = {
    _alias_key(name): canonical
    for canonical in SPECIALIST_REGISTRY
    for name in (canonical, *_ALIASES[canonical])
}


def canonical_specialist(name: str) -> str:
    canonical = _NAMES.get(_alias_key(name))
    if canonical is None:
        raise ValueError("Unknown specialist identifier.")
    return canonical
