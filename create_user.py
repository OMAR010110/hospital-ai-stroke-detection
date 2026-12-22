"""Command-line tool to add a user.

Usage:
    python create_user.py <username>

The password is typed twice at a hidden prompt; it is never passed on the command line.
"""

import argparse
import getpass
import sys

import auth


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a user for the Hospital AI app.")
    parser.add_argument("username", help="the new user's login name")
    args = parser.parse_args()

    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        print("Passwords do not match. No user created.")
        return 1

    try:
        auth.create_user(args.username, password)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    print(f"User '{args.username.strip()}' created.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
