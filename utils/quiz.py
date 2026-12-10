"""Checks the AI output and calculates scores."""
import json

def parse_quiz(text: str, count: int) -> list:
    """AI output can be wrong, so validate every question."""
    try:
        items = json.loads(text)
        good = []
        for q in items:
            opts = q["options"]
            if (q["question"] and len(opts) == 4 and len(set(map(str, opts))) == 4
                    and q["answer"] in (0, 1, 2, 3)):
                good.append({"question": str(q["question"]), "options": [str(o) for o in opts],
                             "answer": int(q["answer"]), "explanation": str(q.get("explanation", ""))})
    except (ValueError, KeyError, TypeError):
        raise ValueError("The AI sent a badly formatted quiz. Please generate again.")
    if not good:
        raise ValueError("No usable questions came back. Please generate again.")
    return good[:count]

def score(questions: list, answers: dict) -> dict:
    correct = sum(answers.get(str(i)) == q["answer"] for i, q in enumerate(questions))
    return {"correct": correct, "total": len(questions),
            "percent": round(correct * 100 / len(questions))}
