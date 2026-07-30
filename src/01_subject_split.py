"""Deprecated compatibility entry point.

The project no longer creates subject-wise image splits.  Successful landmark
extraction must complete before stratification so every class can be validated
in every output split.  Use ``02_extract_landmarks.py`` directly.
"""

from __future__ import annotations

def main() -> None:
    raise SystemExit(
        "Subject-wise splitting has been removed. Run `python src/02_extract_landmarks.py` "
        "to extract all landmarks and create stratified CSV splits."
    )


if __name__ == "__main__":
    main()
