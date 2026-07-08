from __future__ import annotations

from firebase_config import pb_auth, get_firestore
from firebase_admin import firestore
import datetime
import uuid


def register_user(email: str, password: str) -> dict:
    try:
        user = pb_auth.create_user_with_email_and_password(email, password)
        return {"ok": True, "user": user}
    except Exception as e:
        msg = _extract_error(e)
        return {"ok": False, "error": msg}


def login_user(email: str, password: str) -> dict:
    try:
        user = pb_auth.sign_in_with_email_and_password(email, password)
        return {"ok": True, "user": user}
    except Exception as e:
        msg = _extract_error(e)
        return {"ok": False, "error": msg}


def send_password_reset(email: str) -> dict:
    try:
        pb_auth.send_password_reset_email(email)
        return {"ok": True}
    except Exception as e:
        msg = _extract_error(e)
        return {"ok": False, "error": msg}


def _extract_error(e) -> str:
    import json
    _ERROR_MAP = {
        "INVALID_PASSWORD":          "Λάθος κωδικός.",
        "EMAIL_NOT_FOUND":           "Δεν βρέθηκε λογαριασμός με αυτό το email.",
        "INVALID_EMAIL":             "Μη έγκυρο email.",
        "USER_DISABLED":             "Ο λογαριασμός έχει απενεργοποιηθεί.",
        "INVALID_LOGIN_CREDENTIALS": "Λάθος email ή κωδικός.",
        "TOO_MANY_ATTEMPTS_TRY_LATER": "Πολλές αποτυχημένες προσπάθειες. Δοκίμασε αργότερα.",
        "EMAIL_EXISTS":              "Υπάρχει ήδη λογαριασμός με αυτό το email.",
        "WEAK_PASSWORD":             "Ο κωδικός πρέπει να έχει τουλάχιστον 6 χαρακτήρες.",
        "MISSING_PASSWORD":          "Παρακαλώ συμπλήρωσε κωδικό.",
    }
    try:
        body = json.loads(str(e))
        code = body.get("error", {}).get("message", "")
        code_key = code.split(" : ")[0].strip()
        return _ERROR_MAP.get(code_key, "Σφάλμα σύνδεσης. Δοκίμασε ξανά.")
    except Exception:
        return "Σφάλμα σύνδεσης. Δοκίμασε ξανά."



def get_profile(uid: str) -> dict | None:
    db  = get_firestore()
    doc = db.collection("users").document(uid).get()
    return doc.to_dict() if doc.exists else None


def save_profile(uid: str, profile: dict) -> None:
    db = get_firestore()
    db.collection("users").document(uid).set(profile, merge=True)


def build_user_context(profile: dict) -> str:
    name      = profile.get("name", "Φοιτητής")
    year      = profile.get("year", "—")
    direction = profile.get("direction", "—")
    return (
        f"ΣΤΟΙΧΕΙΑ ΧΡΗΣΤΗ:\n"
        f"  Ονοματεπώνυμο : {name}\n"
        f"  Έτος εισαγωγής: {year}\n"
        f"  Κατεύθυνση    : {direction}\n"
        f"Αν ρωτά για μαθήματα/εξεταστικές, δώσε προτεραιότητα στην κατεύθυνσή του."
    )


def save_chat(uid: str, chat_id: str, title: str, messages: list) -> None:
    db   = get_firestore()
    data = {
        "title":      title,
        "messages":   messages,
        "updated_at": datetime.datetime.utcnow().isoformat()
    }
    db.collection("users").document(uid).collection("chats").document(chat_id).set(data, merge=True)


def get_user_chats(uid: str) -> list:
    db = get_firestore()
    try:
        docs = db.collection("users").document(uid).collection("chats").order_by(
            "updated_at", direction=firestore.Query.DESCENDING
        ).stream()
        chats = []
        for doc in docs:
            d = doc.to_dict()
            if not d:
                continue
            d["id"] = doc.id
            chats.append(d)
        return chats
    except Exception as e:
        print("Error fetching chats:", e)
        return []


def get_chat(uid: str, chat_id: str) -> dict | None:
    db  = get_firestore()
    doc = db.collection("users").document(uid).collection("chats").document(chat_id).get()
    return doc.to_dict() if doc.exists else None


def delete_chat(uid: str, chat_id: str) -> None:
    db = get_firestore()
    db.collection("users").document(uid).collection("chats").document(chat_id).delete()
