"""Print a FILM_ROOM_USERS entry for the Film Room's second grader.

Usage:
    python scripts/film_room_user.py <username> grader

Prompts for the password (twice, hidden) and prints one entry for the
FILM_ROOM_USERS environment variable. Append it to the existing value
(entries are separated by ';'). This config route still works, but the
owner can also add the second grader directly in the portal (the
Graders card on the Prospect Scouting hub), which persists the grader
in the film_graders table instead — no env edit, no redeploy.

The owner (Kaedon) needs no entry and gets none here: he signs into
the scouting portal with the site admin password (ADMIN_PASSWORD),
the same password as /admin/analytics. A grader entry works ONLY for
scouting — it never opens the Analytics avenue.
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
    if role == "owner":
        print("The owner signs in with the site admin password "
              "(ADMIN_PASSWORD); no FILM_ROOM_USERS entry is needed.")
        return 2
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
