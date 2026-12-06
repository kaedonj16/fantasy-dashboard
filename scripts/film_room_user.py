"""Print a FILM_ROOM_USERS entry for the Film Room scouting login.

Usage:
    python scripts/film_room_user.py <username> <owner|grader>

Prompts for the password (twice, hidden) and prints one entry for the
FILM_ROOM_USERS environment variable. Append it to the existing value
(entries are separated by ';'). Adding the second Film Room user is
this config change only — no code edit, no redeploy of logic.
"""
from __future__ import annotations

import getpass
import sys

from werkzeug.security import generate_password_hash


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[2] not in ("owner", "grader"):
        print(__doc__)
        return 2
    username, role = argv[1], argv[2]
    if ":" in username or ";" in username:
        print("username may not contain ':' or ';'")
        return 2
    pw = getpass.getpass("Password: ")
    if not pw:
        print("empty password; nothing printed")
        return 2
    if pw != getpass.getpass("Repeat password: "):
        print("passwords do not match; nothing printed")
        return 2
    print(f"{username}:{generate_password_hash(pw)}:{role}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
