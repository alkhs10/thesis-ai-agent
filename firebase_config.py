import os
import pyrebase
import firebase_admin
from firebase_admin import credentials, firestore
from dotenv import load_dotenv

load_dotenv()

FIREBASE_CONFIG = {
    "apiKey":            os.environ["FIREBASE_API_KEY"],
    "authDomain":        os.environ["FIREBASE_AUTH_DOMAIN"],
    "projectId":         os.environ["FIREBASE_PROJECT_ID"],
    "storageBucket":     os.environ["FIREBASE_STORAGE_BUCKET"],
    "messagingSenderId": os.environ["FIREBASE_MESSAGING_SENDER_ID"],
    "appId":             os.environ["FIREBASE_APP_ID"],
    "databaseURL":       ""
}

firebase = pyrebase.initialize_app(FIREBASE_CONFIG)
pb_auth  = firebase.auth()


def get_firestore():
    try:
        firebase_admin.get_app()
    except ValueError:
        service_account_path = os.environ.get("FIREBASE_SERVICE_ACCOUNT", "serviceAccount.json")
        cred = credentials.Certificate(service_account_path)
        firebase_admin.initialize_app(cred)
    return firestore.client()
