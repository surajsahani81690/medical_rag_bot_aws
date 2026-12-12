from psycopg.rows import dict_row 
from psycopg_pool import ConnectionPool 
from langgraph.checkpoint.postgres import PostgresSaver 
import os 

def create_database_resources():
    pool = ConnectionPool(
        conninfo=os.environ["DB_URI"],
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0, 
            "row_factory": dict_row
        }
    )

    try: 
        with pool.connection() as conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS thread_titles (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT
                    )
            """)
        checkpointer = PostgresSaver(pool)

        checkpointer.setup() 
        return pool, checkpointer

    except Exception:
        pool.close()
        raise 

def save_title(pool, thread_id, title):

    with pool.connection() as conn:

        conn.execute(
            """
            INSERT INTO thread_titles (thread_id, title)
            VALUES (%s, %s) 
            ON CONFLICT (thread_id) DO NOTHING
            """,
            (thread_id, title)
        )

def load_titles(pool):

    with pool.connection() as conn:

        rows = conn.execute(
            "SELECT thread_id, title FROM thread_titles"
        ).fetchall()

    return {
        row["thread_id"]: row["title"]
        for row in rows
    }