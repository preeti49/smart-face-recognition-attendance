"""Database initialization and initial administrator bootstrap script.

Run from the project root:
    python -m database.init_db
"""

import getpass
import os
import sys

from config import Config
from src.authentication import AuthService
from src.database import DatabaseManager


def initialize_database(
    db_path=Config.DATABASE_PATH,
    admin_username: str | None = None,
    admin_password: str | None = None,
) -> DatabaseManager:
    """Create database tables and optionally seed the initial administrator."""
    db = DatabaseManager(db_path)
    db.initialize_schema()

    if db.count_admins() == 0:
        env_user = admin_username or os.getenv("ADMIN_USERNAME")
        env_pass = admin_password or os.getenv("ADMIN_PASSWORD")

        if env_user and env_pass:
            auth = AuthService(db)
            auth.register_admin(env_user, env_pass)
            print(f"Created initial administrator '{env_user}'.")
        elif sys.stdin.isatty():
            print("No administrator account found. Create the initial admin account:")
            username = input("Admin username (3-32 chars): ").strip()
            password = getpass.getpass("Admin password (min 8 chars): ")
            confirm = getpass.getpass("Confirm password: ")
            if password != confirm:
                raise ValueError("Passwords do not match.")
            auth = AuthService(db)
            auth.register_admin(username, password)
            print(f"Created initial administrator '{username}'.")
        else:
            print(
                "Schema initialized with 0 admins. Set ADMIN_USERNAME and ADMIN_PASSWORD "
                "or run interactively to create an admin account."
            )
    else:
        print("Database schema verified; administrator account already exists.")

    return db


if __name__ == "__main__":
    initialize_database()
