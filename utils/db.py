"""SQLite storage for uploaded documents, quizzes and study history."""
import json, sqlite3
from contextlib import closing

DB = "studybuddy.db"


def run(sql, args=()):
    with closing(sqlite3.connect(DB)) as con, con:
        con.row_factory = sqlite3.Row
        cur = con.execute(sql, args)
        return cur.lastrowid, [dict(r) for r in cur.fetchall()]


def init():
    run("""CREATE TABLE IF NOT EXISTS quizzes(id INTEGER PRIMARY KEY, topic TEXT,
        difficulty TEXT, questions TEXT, answers TEXT DEFAULT '{}', percent INTEGER)""")
    run("""CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, name TEXT NOT NULL,
        content TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        indexed INTEGER DEFAULT 0, chunk_count INTEGER DEFAULT 0, index_error TEXT DEFAULT '')""")
    # Migrate an existing Study Buddy database without deleting the student's saved records.
    columns = {row["name"] for row in run("PRAGMA table_info(documents)")[1]}
    for name, definition in (("indexed", "INTEGER DEFAULT 0"), ("chunk_count", "INTEGER DEFAULT 0"), ("index_error", "TEXT DEFAULT ''")):
        if name not in columns:
            run(f"ALTER TABLE documents ADD COLUMN {name} {definition}")


def create(topic, difficulty, questions):
    return run("INSERT INTO quizzes(topic,difficulty,questions) VALUES(?,?,?)",
               (topic, difficulty, json.dumps(questions)))[0]


def get(quiz_id):
    rows = run("SELECT * FROM quizzes WHERE id=?", (quiz_id,))[1]
    if not rows: return None
    row = rows[0]
    row["questions"], row["answers"] = json.loads(row["questions"]), json.loads(row["answers"])
    return row


def save(quiz_id, answers, percent):
    run("UPDATE quizzes SET answers=?, percent=? WHERE id=?", (json.dumps(answers), percent, quiz_id))


def history():
    return run("SELECT id,topic,difficulty,percent FROM quizzes WHERE percent IS NOT NULL ORDER BY id DESC LIMIT 10")[1]


def add_document(name, content):
    return run("INSERT INTO documents(name,content) VALUES(?,?)", (name, content))[0]


def set_document_index_status(document_id, indexed, chunk_count=0, error=""):
    run("UPDATE documents SET indexed=?, chunk_count=?, index_error=? WHERE id=?",
        (1 if indexed else 0, int(chunk_count), error[:500], document_id))


def documents():
    return run("SELECT id,name,created_at,LENGTH(content) AS characters,indexed,chunk_count,index_error FROM documents ORDER BY id DESC")[1]


def get_document(document_id):
    rows = run("SELECT * FROM documents WHERE id=?", (document_id,))[1]
    return rows[0] if rows else None


def delete_document(document_id):
    run("DELETE FROM documents WHERE id=?", (document_id,))
