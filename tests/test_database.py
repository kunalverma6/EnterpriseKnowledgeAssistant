
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


def main():

    engine = create_engine(DATABASE_URL)

    try:
        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT version();")
            )

            print("PostgreSQL connection successful!")
            print(result.scalar())

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
