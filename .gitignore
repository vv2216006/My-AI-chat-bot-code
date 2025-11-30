import os
import sys
import platform
import logging
import datetime
import pickle
import smtplib
import webbrowser
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


# Setup logging


try:
    import numpy as np
except Exception:
    np = None
# Optional third-party imports with graceful fallback
try:
    import requests
except Exception:
    requests = None

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

try:
    import pywhatkit as kit
except Exception:
    kit = None

try:
    import speech_recognition as sr
except Exception:
    sr = None
try:
    import pyttsx3
except Exception:
    pyttsx3 = None
try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    import cv2
except Exception:
    cv2 = None

# numpy import is handled above; provide a safe lazy loader for DeepFace
def get_deepface():
    """Lazily import and cache the deepface module; return module or None."""
    global deepface
    try:
        if deepface is not None:
            return deepface
    except NameError:
        deepface = None

    try:
        #import deepface as _df        deepface = "df
        return deepface
    except Exception:
        deepface = None
        return None

# Google Cloud storage (optional)
try:
    from google.cloud import storage
except Exception:
    storage = None

# Wikipedia (optional)
try:
    import wikipediaapi
except Exception:
    wikipediaapi = None

# -------------------------------
#  TTS Engine Initialization (male voice preference)
# -------------------------------
engine = None
voices = []
if pyttsx3 is not None:
    try:
        engine = pyttsx3.init('sapi5' if platform.system().lower().startswith('win') else None)
        voices = engine.getProperty('voices') or []
    except Exception as e:
        logging.warning(f"pyttsx3 init failed: {e}")
        engine = None
        voices = []

def choose_male_voice(voices_list):
    for v in voices_list:
        name = getattr(v, 'name', '') or ''
        id_ = getattr(v, 'id', None)
        lname = name.lower()
        if any(k in lname for k in ('male', 'david', 'mark', 'michael', 'kevin', 'alex')):
            return id_
    return getattr(voices_list[0], 'id', None) if voices_list else None

language_voices = {
    'english': None,
    'hindi': None,
    'telugu': None,
    'tamil': None
}

if voices:
    for v in voices:
        name = getattr(v, 'name', '').lower()
        vid = getattr(v, 'id', None)
        if 'hindi' in name:
            language_voices['hindi'] = vid
        elif 'telugu' in name:
            language_voices['telugu'] = vid
        elif 'tamil' in name:
            language_voices['tamil'] = vid
    male_voice = choose_male_voice(voices)
    language_voices['english'] = male_voice or language_voices['english'] or (getattr(voices[0], 'id', None))

current_language = 'english'
if engine and language_voices.get(current_language):
    try:
        engine.setProperty('voice', language_voices[current_language])
    except Exception:
        pass

def speak(text, lang='english'):
    try:
        if engine:
            engine.say(text)
            engine.runAndWait()
        else:
            print(f"JARVIS [{lang}]: {text}")
    except Exception as e:
        print(f"TTS failed: {e}")
        print(f"JARVIS [{lang}] (fallback): {text}")

# -------------------------------
#  LISTEN (speech recognition) with safe fallback
# -------------------------------
def listen(prompt=None, timeout=6):
    if prompt:
        speak(prompt, current_language)
    if sr is None:
        try:
            query = input('Speech recognition not available. Type your command: ')
            return query.lower().strip() if query else None
        except Exception:
            return None

    try:
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            print('Listening...')
            audio = recognizer.listen(source, phrase_time_limit=timeout)
        print('Recognizing...')
        query = recognizer.recognize_google(audio, language='en-in')
        print(f'You said: {query}')
        return query.lower().strip()
    except sr.UnknownValueError:
        speak("Sorry, I couldn't understand what you said.", current_language)
    except sr.RequestError as e:
        speak("There was an error with the speech recognition service.", current_language)
    except Exception as e:
        speak(f"Voice input failed: {e}", current_language)
    return None

# -------------------------------
# Config and constants
# -------------------------------
GOOGLE_CLOUD_BUCKET_NAME = os.environ.get('GOOGLE_CLOUD_BUCKET_NAME', 'your-bucket-name')
GOOGLE_CREDENTIALS_JSON = os.environ.get('GOOGLE_CREDENTIALS_JSON', 'gcloud_key.json')
FACES_FOLDER = 'faces'
FACE_DB_PATH = 'face_db.pkl'     # cached embeddings -> {person: [ (img_path, embedding) , ... ] }
REMINDERS_FILE = 'reminders.pkl'

if GOOGLE_CREDENTIALS_JSON:
    os.environ.setdefault('GOOGLE_APPLICATION_CREDENTIALS', GOOGLE_CREDENTIALS_JSON)

SENDER_EMAIL = os.environ.get('SENDER_EMAIL')
SENDER_APP_PASSWORD = os.environ.get('SENDER_APP_PASSWORD')

# -------------------------------
# Utilities: open websites, play music, WhatsApp, email
# -------------------------------
def open_website(url, speak_msg=None):
    try:
        webbrowser.open(url)
        if speak_msg:
            speak(speak_msg, current_language)
    except Exception as e:
        logging.error(f"open_website error: {e}")
        speak("Could not open website.", current_language)

def play_music():
    speak('What song or artist would you like to listen to?', current_language)
    song = listen()
    if not song:
        speak('No song provided.', current_language)
        return
    speak(f'Playing {song} on YouTube.', current_language)
    if kit:
        try:
            kit.playonyt(song)
        except Exception as e:
            logging.error(f"pywhatkit.playonyt error: {e}")
            speak('Failed to play the requested song.', current_language)
    else:
        open_website(f'https://www.youtube.com/results?search_query={song.replace(" ", "+")}')

def send_whatsapp_message_flow():
    speak('Please type or say the recipient phone number including country code (digits only).', current_language)
    number = listen()
    if not number:
        speak('No number provided.', current_language)
        return
    number = ''.join(ch for ch in number if ch.isdigit() or ch == '+')
    if not number.startswith('+'):
        number = '+' + number
    speak('What message should I send?', current_language)
    message = listen()
    if not message:
        speak('No message provided.', current_language)
        return
    if not kit:
        speak('pywhatkit is not installed; cannot send WhatsApp messages.', current_language)
        return
    try:
        kit.sendwhatmsg_instantly(number, message)
        speak('Message sent.', current_language)
    except Exception as e:
        logging.error(f"WhatsApp send error: {e}")
        speak('Failed to send WhatsApp message.', current_language)

def send_gmail_message():
    if not SENDER_EMAIL or not SENDER_APP_PASSWORD:
        speak('Email credentials are not set in environment variables.', current_language)
        return
    speak('Please tell me the recipient email address.', current_language)
    recipient = listen()
    if not recipient:
        speak('No recipient provided.', current_language)
        return
    speak('What is the subject?', current_language)
    subject = listen() or ''
    speak('What is the message body?', current_language)
    body = listen() or ''
    try:
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = recipient
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        speak('Email sent successfully.', current_language)
    except Exception as e:
        logging.error(f'Email send failed: {e}')
        speak('Failed to send email.', current_language)

# -------------------------------
# Webpage scanning (best-effort)
# -------------------------------
def scan_web_page():
    if requests is None or BeautifulSoup is None:
        speak('Required libraries requests or BeautifulSoup are missing.', current_language)
        return
    speak('Please type or speak the URL to scan.', current_language)
    url = listen()
    if not url:
        speak('No URL provided.', current_language)
        return
    try:
        resp = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
        soup = BeautifulSoup(resp.text, 'html.parser')
        links = [a.get('href') for a in soup.find_all('a', href=True)]
        images = [img.get('src') for img in soup.find_all('img', src=True)]
        text = soup.get_text(separator=' ', strip=True)
        speak(f'Found {len(links)} links and {len(images)} images. Showing a preview.', current_language)
        return {'links': links, 'images': images, 'content_preview': text[:500]}
    except Exception as e:
        logging.error(f'scan_web_page error: {e}')
        speak('Failed to scan the webpage.', current_language)
        return {'error': str(e)}

# -------------------------------
# DeepFace-based face DB / capture / recognize
# -------------------------------
def ensure_face_folders():
    os.makedirs(FACES_FOLDER, exist_ok=True)

def capture_images(person_name, count=5):
    ensure_face_folders()
    person_dir = os.path.join(FACES_FOLDER, person_name)
    os.makedirs(person_dir, exist_ok=True)
    if cv2 is None:
        speak('OpenCV is not available; creating placeholders instead.', current_language)
        for i in range(count):
            open(os.path.join(person_dir, f'placeholder_{i}.txt'), 'w').close()
        speak('Placeholders created.', current_language)
        return
    try:
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            speak('Webcam not available.', current_language)
            return
        captured = 0
        speak('Starting capture. Press q to stop early.', current_language)
        while captured < count:
            ret, frame = cam.read()
            if not ret:
                break
            fname = os.path.join(person_dir, f'{person_name}_{captured}.jpg')
            cv2.imwrite(fname, frame)
            captured += 1
            speak(f'Captured image {captured}', current_language)
            # small delay so user can move
            cv2.waitKey(300)
        cam.release()
        cv2.destroyAllWindows()
        speak(f'Capture finished. {captured} images saved for {person_name}.', current_language)
        # Invalidate DB cache so next build includes new images
        try:
            if os.path.exists(FACE_DB_PATH):
                os.remove(FACE_DB_PATH)
        except Exception:
            pass
    except Exception as e:
        logging.error(f'capture_images error: {e}')
        speak('Failed to capture images.', current_language)

def build_face_db(force_rebuild=False):
    """
    Build a small local DB of embeddings:
    FACE_DB_PATH -> { person_name: [ (img_path, embedding_vector), ... ] }
    This speeds up recognition vs calling DeepFace.find repeatedly.
    """
    df = get_deepface()
    if df is None or cv2 is None:
        speak('DeepFace or OpenCV not available; cannot build face DB.', current_language)
        return {}
    if os.path.exists(FACE_DB_PATH) and not force_rebuild:
        try:
            with open(FACE_DB_PATH, 'rb') as f:
                db = pickle.load(f)
            return db
        except Exception:
            pass

    db = {}
    for person in os.listdir(FACES_FOLDER) if os.path.exists(FACES_FOLDER) else []:
        folder = os.path.join(FACES_FOLDER, person)
        if not os.path.isdir(folder):
            continue
        db[person] = []
        for imgfile in os.listdir(folder):
            path = os.path.join(folder, imgfile)
            try:
                # DeepFace.represent returns a list of embeddings for the image
                rep = df.DeepFace.represent(img_path = path, model_name = 'Facenet', enforce_detection=False)
                # rep may be a list of dicts depending on version; normalize to vector
                if isinstance(rep, list) and rep:
                    vec = rep[0].get('embedding') if isinstance(rep[0], dict) else rep[0]
                else:
                    vec = rep
                db[person].append((path, vec))
            except Exception as e:
                logging.warning(f"Skipping {path}: {e}")
    try:
        with open(FACE_DB_PATH, 'wb') as f:
            pickle.dump(db, f)
    except Exception as e:
        logging.warning(f"Could not save face DB: {e}")
    speak('Face database built.', current_language)
    return db

def _cosine_distance(a, b):
    # safe cosine distance
    import numpy as np
    a = np.array(a)
    b = np.array(b)
    if a.shape != b.shape:
        return 1.0
    # cosine similarity
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    sim = np.dot(a, b) / denom
    # convert to distance (0 = same, 1 = different)
    return 1.0 - sim

def recognize_faces():
    """
    Real-time recognition loop using prebuilt DB (build_face_db).
    This will compute embedding for each detected face and compare to DB.
    """
    df = get_deepface()
    if df is None or cv2 is None:
        speak('DeepFace or OpenCV not available; cannot run recognition.', current_language)
        return
    db = build_face_db()
    if not db:
        speak('No faces in database. Capture faces first.', current_language)
        return
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        speak('Webcam not available.', current_language)
        return
    speak('Starting face recognition. Press q to quit.', current_language)
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                break
            # save temp frame to file because DeepFace expects a path or array
            # We'll pass the array directly to DeepFace.represent
            try:
                reps = df.DeepFace.represent(img_path = frame, model_name = 'Facenet', enforce_detection=False)
                # reps may be list or single vector
                if isinstance(reps, list) and reps:
                    embedding = reps[0].get('embedding') if isinstance(reps[0], dict) else reps[0]
                else:
                    embedding = reps
            except Exception:
                # if representation fails (no face) just show frame
                embedding = None

            display_frame = frame.copy()
            label = None
            if embedding is not None:
                # find best match across DB
                best_person = None
                best_score = 1.0  # lower is better (cosine distance)
                for person, items in db.items():
                    for _, vec in items:
                        try:
                            dist = _cosine_distance(embedding, vec)
                            if dist < best_score:
                                best_score = dist
                                best_person = person
                        except Exception:
                            continue
                # threshold: DeepFace recommend ~0.35-0.5 depending on model; tune as needed
                threshold = 0.45
                if best_person and best_score <= threshold:
                    label = f"{best_person} ({best_score:.2f})"
                    speak(f'Hello {best_person}, welcome back.', current_language)
                else:
                    label = f"Unknown ({best_score:.2f})"
            # draw label on frame
            cv2.putText(display_frame, label or 'No face', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow('Jarvis Face Recognition', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()
        speak('Face recognition stopped.', current_language)

# -------------------------------
# Cloud upload / download (optional)
# -------------------------------
def upload_model_to_gcloud():
    if storage is None:
        speak('google-cloud-storage not installed; cannot upload.', current_language)
        return
    try:
        client = storage.Client()
        bucket = client.bucket(GOOGLE_CLOUD_BUCKET_NAME)
        blob = bucket.blob(os.path.basename(FACE_DB_PATH))
        blob.upload_from_filename(FACE_DB_PATH)
        speak('Model uploaded to Google Cloud.', current_language)
    except Exception as e:
        logging.error(f'gcloud upload error: {e}')
        speak('Failed to upload model.', current_language)

def download_model_from_gcloud():
    if storage is None:
        speak('google-cloud-storage not installed; cannot download.', current_language)
        return
    try:
        client = storage.Client()
        bucket = client.bucket(GOOGLE_CLOUD_BUCKET_NAME)
        blob = bucket.blob(os.path.basename(FACE_DB_PATH))
        blob.download_to_filename(FACE_DB_PATH)
        speak('Model downloaded from Google Cloud.', current_language)
    except Exception as e:
        logging.error(f'gcloud download error: {e}')
        speak('Failed to download model.', current_language)

# -------------------------------
# Reminders (file-backed)
# -------------------------------
def add_reminder():
    speak('What should I remind you about?', current_language)
    text = listen()
    if not text:
        speak('No reminder text provided.', current_language)
        return
    try:
        reminders = []
        if os.path.exists(REMINDERS_FILE):
            with open(REMINDERS_FILE, 'rb') as f:
                reminders = pickle.load(f)
        reminders.append({'text': text, 'time': datetime.datetime.now().isoformat()})
        with open(REMINDERS_FILE, 'wb') as f:
            pickle.dump(reminders, f)
        speak('Reminder added.', current_language)
    except Exception as e:
        logging.error(f'add_reminder error: {e}')
        speak('Failed to save reminder.', current_language)

def check_reminders():
    if not os.path.exists(REMINDERS_FILE):
        speak('There are no reminders.', current_language)
        return
    try:
        with open(REMINDERS_FILE, 'rb') as f:
            reminders = pickle.load(f)
        for r in reminders:
            speak(f"Reminder: {r.get('text')}", current_language)
    except Exception as e:
        logging.error(f'check_reminders error: {e}')
        speak('Failed to read reminders.', current_language)

# -------------------------------
# Wikipedia helper (optional)
# -------------------------------
def get_wikipedia_summary(query, lang='en'):
    if wikipediaapi is None:
        return 'wikipediaapi not installed; cannot fetch summaries.'
    try:
        wiki = wikipediaapi.Wikipedia(user_agent='JarvisAI/1.0', language=lang)
        page = wiki.page(query)
        if page.exists():
            return page.summary[:500]
        return 'No page found.'
    except Exception as e:
        logging.error(f'wikipedia error: {e}')
        return f'Error: {e}'

# -------------------------------
# Simple greeting and main loop
# -------------------------------
def wishme():
    hour = int(datetime.datetime.now().hour)
    if 0 <= hour < 12:
        speak('Good morning.')
    elif 12 <= hour < 18:
        speak('Good afternoon.')
    else:
        speak('Good evening.')
    speak('I am JARVIS. How can I assist you?', current_language)

def process_command():
    wishme()
    while True:
        speak('What would you like to do?', current_language)
        command = listen()
        print(f'Command received: {command}')
        if not command:
            continue
        cmd = command.lower()

        if 'send a whatsapp message' in cmd or ('whatsapp' in cmd and 'send' in cmd):
            send_whatsapp_message_flow()
        elif 'open google' in cmd or 'open chrome' in cmd:
            open_website('https://www.google.com', 'Opening Google')
        elif 'open whatsapp' in cmd and 'web' in cmd:
            open_website('https://web.whatsapp.com', 'Opening WhatsApp Web')
        elif 'open youtube' in cmd:
            open_website('https://www.youtube.com', 'Opening YouTube')
        elif 'open netflix' in cmd:
            open_website('https://www.netflix.com', 'Opening Netflix')
        elif 'play music' in cmd or 'play song' in cmd:
            play_music()
        elif 'send email' in cmd or 'send gmail' in cmd:
            send_gmail_message()
        elif 'scan webpage' in cmd or 'analyze website' in cmd:
            scan_web_page()
        elif 'which languages' in cmd or 'which language' in cmd:
            available = [k for k, v in language_voices.items() if v]
            if not available:
                available = list(language_voices.keys())
            speak('I can speak: ' + ', '.join(available), current_language)
        elif 'add reminder' in cmd:
            add_reminder()
        elif 'check reminders' in cmd:
            check_reminders()
        elif 'capture face' in cmd or 'add face' in cmd:
            speak('Please say the person name for face data.', current_language)
            name = listen()
            if name:
                capture_images(name)
            else:
                speak('No name provided.', current_language)
        elif 'train model' in cmd:
            # for DeepFace we just build the DB
            speak('Building face database. This may take a moment.', current_language)
            build_face_db(force_rebuild=True)
        elif 'recognize face' in cmd or 'who is there' in cmd:
            recognize_faces()
        elif 'upload model' in cmd:
            upload_model_to_gcloud()
        elif 'download model' in cmd:
            download_model_from_gcloud()
        elif 'wikipedia' in cmd or 'who is' in cmd:
            speak('What would you like to search on Wikipedia?', current_language)
            q = listen()
            if q:
                summary = get_wikipedia_summary(q, 'en')
                speak(summary, current_language)
        elif 'exit' in cmd or 'goodbye' in cmd or 'stop' in cmd:
            speak('Goodbye!', current_language)
            break
        else:
            speak("Sorry, I didn't understand that command.", current_language)

if __name__ == '__main__':
    try:
        print('Starting JARVIS...')
        process_command()
    except KeyboardInterrupt:
        print('\nInterrupted by user. Exiting...')
        sys.exit(0)
    except Exception as e:
        logging.exception(f'Fatal error: {e}')
        speak('An unrecoverable error occurred. Check the logs.', current_language)
