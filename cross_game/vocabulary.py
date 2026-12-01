"""The features both games share, and the projection of each game's footprint onto them."""

import pandas as pd

# Keep is not shared: JHG keep is leftover budget, Diplomacy keep is defence only.
SHARED_FEATURES = ("retaliation", "take_hurt")

# The footprint column each shared feature is read from; pairing take with hurt is Adam's call.
SOURCE_COLUMNS: dict[str, dict[str, str]] = {
    "jhg": {"retaliation": "take_from_last_attackers", "take_hurt": "take"},
    "diplomacy": {"retaliation": "retaliation", "take_hurt": "hurt_share"},
}


def project_footprint(game: str, footprint: pd.DataFrame) -> pd.DataFrame:
    """A new frame, one column per shared feature; `KeyError` if the game cannot supply one."""
    if game not in SOURCE_COLUMNS:
        raise KeyError(f"no mapping for game {game!r}; known: {list(SOURCE_COLUMNS)}")
    columns = SOURCE_COLUMNS[game]
    missing = [column for column in columns.values() if column not in footprint.columns]
    if missing:
        raise KeyError(f"{game} footprint lacks {missing}")
    return pd.DataFrame({feature: footprint[columns[feature]] for feature in SHARED_FEATURES})
