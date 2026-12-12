
"""MongoDB storage for Study Buddy documents, quizzes and history."""
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from pymongo import MongoClient, ReturnDocument

load_dotenv()

client = None
database = None


def init():
    global client, database

    uri = os.getenv("MONGO_URI")
    if not uri:
        raise RuntimeError("MONGO_URI is missing from environment variables.")

    client = MongoClient(uri, serverSelectionTimeoutMS=10000)
    client.admin.command("ping")

    database = client[os.getenv("MONGO_DB_NAME", "study_buddy")]

    database.documents.create_index("id", unique=True)
    database.quizzes.create_index("id", unique=True)


def next_id(collection_name):
    result = database.counters.find_one_and_update(
        {"_id": collection_name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER
    )
    return result["seq"]


def add_document(name, content):
    doc_id = next_id("documents")
    database.documents.insert_one({
        "id": doc_id,
        "name": name,
        "content": content,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "indexed": 0,
        "chunk_count": 0,
        "index_error": ""
    })
    return doc_id


def get_document(document_id):
    return database.documents.find_one(
        {"id": document_id}, {"_id": 0}
    )


def set_document_index_status(document_id, indexed, chunk_count=0, error=""):
    database.documents.update_one(
        {"id": document_id},
        {"$set": {
            "indexed": 1 if indexed else 0,
            "chunk_count": int(chunk_count),
            "index_error": error[:2000]
        }}
    )


def documents():
    return list(database.documents.find(
        {},
        {"_id": 0, "content": 0}
    ).sort("id", -1))


def delete_document(document_id):
    database.documents.delete_one({"id": document_id})


def create(topic, difficulty, questions):
    quiz_id = next_id("quizzes")
    database.quizzes.insert_one({
        "id": quiz_id,
        "topic": topic,
        "difficulty": difficulty,
        "questions": questions,
        "answers": {},
        "percent": None
    })
    return quiz_id


def get(quiz_id):
    return database.quizzes.find_one(
        {"id": quiz_id}, {"_id": 0}
    )


def save(quiz_id, answers, percent):
    database.quizzes.update_one(
        {"id": quiz_id},
        {"$set": {"answers": answers, "percent": percent}}
    )


def history():
    return list(database.quizzes.find(
        {"percent": {"$ne": None}},
        {"_id": 0, "id": 1, "topic": 1, "difficulty": 1, "percent": 1}
    ).sort("id", -1).limit(10))
