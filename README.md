# DS UniPi Ψηφιακός Βοηθός

Ψηφιακός βοηθός φοιτητών του Τμήματος Ψηφιακών Συστημάτων — Πανεπιστήμιο Πειραιώς.  
Βασίζεται σε αρχιτεκτονική RAG (Retrieval-Augmented Generation) με Firebase, Qdrant, BGE-M3 και Gemini.

---

## Τεχνολογίες

| Στρώμα | Τεχνολογία |
|--------|-----------|
| UI | Streamlit |
| Embeddings | BGE-M3 μέσω Ollama |
| Vector DB | Qdrant (local) |
| LLM | Google Gemini API |
| Auth & DB | Firebase (Auth + Firestore) |

---

## Προαπαιτούμενα

- Python 3.10+
- [Ollama](https://ollama.com) — εγκατεστημένο και να τρέχει στο παρασκήνιο
- Google API Key — από το [Google AI Studio](https://aistudio.google.com)
- Firebase Project — δωρεάν από το [Firebase Console](https://console.firebase.google.com)

---

## Εγκατάσταση

### 1. Κατέβασε το μοντέλο embeddings

```bash
ollama pull bge-m3
```

### 2. Εγκατάσταση Python πακέτων

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Ρύθμιση αρχείου `.env`

Αντίγραψε το `.env.example` σε `.env`:

```bash
cp .env.example .env
```

Άνοιξε το `.env` και συμπλήρωσε τα παρακάτω:

```env
# Google Gemini API Key
# Πήγαινε στο https://aistudio.google.com → Get API key
GOOGLE_API_KEY=your_google_api_key_here

# Firebase — τα βρίσκεις στο Firebase Console:
# Project Settings → General → Your apps → Web app → SDK setup
FIREBASE_API_KEY=your_firebase_api_key
FIREBASE_AUTH_DOMAIN=your-project.firebaseapp.com
FIREBASE_PROJECT_ID=your-project-id
FIREBASE_STORAGE_BUCKET=your-project.appspot.com
FIREBASE_MESSAGING_SENDER_ID=123456789
FIREBASE_APP_ID=1:123456789:web:abcdef123456

# Διαδρομή του αρχείου Firebase Admin SDK (βλ. παρακάτω)
FIREBASE_SERVICE_ACCOUNT=serviceAccount.json
```

### 4. Ρύθμιση `serviceAccount.json`

Το αρχείο αυτό χρειάζεται για να μπορεί η εφαρμογή να γράφει/διαβάζει από το Firestore.

1. Πήγαινε στο [Firebase Console](https://console.firebase.google.com)
2. Επέλεξε το project σου
3. Πήγαινε: **Project Settings → Service Accounts**
4. Κάνε κλικ στο **"Generate new private key"**
5. Κατέβασε το JSON και βάλτο στον φάκελο του project με το όνομα `serviceAccount.json`

> Η δομή του αρχείου φαίνεται στο `serviceAccount.example.json` που υπάρχει στο repo.

### 5. Firebase Console — ενεργοποίηση υπηρεσιών

Στο Firebase Console του project σου:

- **Authentication → Sign-in method**: Ενεργοποίησε `Email/Password`
- **Firestore Database**: Δημιούργησε βάση σε **Native mode**

---

## Εκτέλεση

```bash
streamlit run app.py
```

Η εφαρμογή ανοίγει στον browser. Κάνε Register/Login για να αρχίσεις.

---

## Δημιουργία / Ανανέωση Βάσης Γνώσης

Η διανυσματική βάση (Qdrant) **δεν** συμπεριλαμβάνεται στο repository. Πρέπει να δημιουργηθεί τοπικά πριν την πρώτη χρήση.

**Βήμα 1:** Βεβαιώσου ότι το Ollama τρέχει (`ollama serve`) και το μοντέλο BGE-M3 είναι εγκατεστημένο.

**Βήμα 2:** Τρέξε:

```bash
python build_db.py
```

Το script διαβάζει αυτόματα όλα τα PDF από τον φάκελο `ds_docs/`, τα μετατρέπει σε διανύσματα (embeddings) μέσω του Ollama/BGE-M3 και τα αποθηκεύει τοπικά στο φάκελο `qdrant_db/`.

> Για να προσθέσεις νέο έγγραφο: βάλε το PDF μέσα στο `ds_docs/` και ξανατρέξε `python build_db.py`.
## Αντιμετώπιση Προβλημάτων

| Πρόβλημα | Λύση |
|----------|------|
| Ollama not running | Ξεκίνα το Ollama app ή τρέξε `ollama serve` |
| Firebase error | Έλεγξε τα keys στο `.env` και το `serviceAccount.json` |
| Βάση κενή / δεν απαντά | Τρέξε `python build_db.py` |
| Error 429 Gemini | Άλλαξε μοντέλο από το sidebar — το fallback `gemini-1.5-flash` ενεργοποιείται αυτόματα |
