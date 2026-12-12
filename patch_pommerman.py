"""Small compatibility patch for Pommerman 0.2.0 on modern Python.

Pommerman (2018) calls ``random.sample(set, 1)``, which Python >= 3.11 no
longer accepts. This script patches the installed copy in place.

Run once after installing pommerman:
    python patch_pommerman.py
"""

import pathlib
import pommerman
import pommerman.utility

OLD = "random.sample(coordinates, 1)[0]"
NEW = "random.sample(sorted(coordinates), 1)[0]"


def main():
    path = pathlib.Path(pommerman.utility.__file__)
    text = path.read_text()
    if NEW in text:
        print(f"Already patched: {path}")
        return
    if OLD not in text:
        raise SystemExit(f"Pattern not found in {path}; patch manually.")
    path.write_text(text.replace(OLD, NEW))
    print(f"Patched {path}")


if __name__ == "__main__":
    main()
