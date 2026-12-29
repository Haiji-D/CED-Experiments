"""Only the redundant H40 diagnostic changed for these saved features."""

EVERY_ROW = "1497d35988de92a985a143f6afb021d491ca19e74b78aac21f144a937e714176"
SMOKE_ONLY = "ab7cb8d1d2cad99c5e97cc537c28e89663ef92c1d17a84b48028e292dd17f52a"


def compatible_extraction(previous, current):
    if previous == current:
        return True
    if current["source"]["extract.py"] != SMOKE_ONLY:
        return False
    old_source = {**current["source"], "extract.py": EVERY_ROW}
    return previous == dict(current, source=old_source)
