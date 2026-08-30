#!/usr/bin/env python3
"""
Single-file voice assistant for Kali Linux.

Optional packages:
    pip install SpeechRecognition PyAudio pyttsx3 requests beautifulsoup4 deepface

Optional email configuration through environment variables:
    export JARVIS_SMTP_HOST="smtp.gmail.com"
    export JARVIS_SMTP_PORT="465"
    export JARVIS_SMTP_USER="you@example.com"
    export JARVIS_SMTP_PASSWORD="app-password"
    export JARVIS_SMTP_FROM="you@example.com"

For Gmail, use an App Password instead of your normal account password.
"""

from __future__ import annotations

import atexit
import datetime as dt
import ipaddress
import json
import logging
import os
import re
import smtplib
import sys
import tempfile
import webbrowser
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

# -------------------------------------------------------------------
# Application paths and logging
# -------------------------------------------------------------------

APP_NAME = "Jarvis"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
REMINDERS_FILE = DATA_DIR / "reminders.json"
LOG_FILE = LOG_DIR / "jarvis.log"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(APP_NAME)

# -------------------------------------------------------------------
# Optional dependencies and application state
# -------------------------------------------------------------------

_tts_engine = None
_tts_available = pyttsx3 is not None
_deepface_class = None
_deepface_attempted = False

YES_WORDS = {"yes", "yeah", "y", "confirm", "confirmed", "ok", "okay"}
NO_WORDS = {"no", "nope", "n", "cancel", "stop"}

EXIT_WORDS = {"exit", "quit", "goodbye", "shutdown"}
MAX_PAGE_BYTES = 2_000_000
REQUEST_TIMEOUT = 10

# -------------------------------------------------------------------
# Voice input and text-to-speech
# -------------------------------------------------------------------


def get_tts_engine():
    """Initialize TTS once, then reuse it for the program lifetime."""
    global _tts_engine, _tts_available

    if not _tts_available:
        return None

    if _tts_engine is not None:
        return _tts_engine

    try:
        _tts_engine = pyttsx3.init()
        _tts_engine.setProperty("rate", 175)
        _tts_engine.setProperty("volume", 1.0)
        return _tts_engine
    except Exception as error:
        _tts_available = False
        logger.warning("Text-to-speech is unavailable: %s", error)
        return None


def shutdown_tts():
    """Clean up TTS resources on exit."""
    global _tts_engine

    if _tts_engine is not None:
        try:
            _tts_engine.stop()
        except Exception:
            pass


atexit.register(shutdown_tts)


def speak(text: Any) -> None:
    """Print and, if possible, say a message."""
    message = str(text).strip()
    if not message:
        return

    print(f"{APP_NAME}: {message}")
    logger.info("Assistant: %s", message)

    engine = get_tts_engine()
    if engine is None:
        return

    try:
        engine.say(message)
        engine.runAndWait()
    except Exception as error:
        logger.debug("TTS playback failed: %s", error)


def typed_input(label: str = "You") -> Optional[str]:
    """Read terminal input safely."""
    try:
        value = input(f"{label}: ").strip()
        return value or None
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def listen(
    prompt: Optional[str] = None,
    timeout: int = 6,
    phrase_time_limit: int = 10,
    normalize: bool = True,
) -> Optional[str]:
    """
    Listen using microphone when available; fall back to typed terminal input.

    `normalize=False` preserves text capitalization for reminder or email content.
    """
    if prompt:
        speak(prompt)

    if sr is None:
        response = typed_input()
        return response.lower() if response and normalize else response

    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 0.8
    recognizer.dynamic_energy_threshold = True

    try:
        with sr.Microphone() as source:
            print("Listening... (or wait for typed fallback)")
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(
                source,
                timeout=timeout,
                phrase_time_limit=phrase_time_limit,
            )

        text = recognizer.recognize_google(audio, language="en-US").strip()
        print(f"You: {text}")
        logger.info("Voice command received: %s", text)
        return text.lower() if normalize else text

    except sr.WaitTimeoutError:
        logger.info("Microphone timed out.")
    except sr.UnknownValueError:
        logger.info("Speech was not recognized.")
    except sr.RequestError as error:
        logger.warning("Speech recognition service error: %s", error)
    except Exception as error:
        logger.info("Voice input unavailable: %s", error)

    response = typed_input("You (type)")
    return response.lower() if response and normalize else response


def confirm(action_description: str) -> bool:
    """Require explicit user confirmation before a sensitive action."""
    answer = listen(
        f"Confirmation required. Do you want me to {action_description}? "
        "Please say yes or no."
    )

    if not answer:
        speak("No confirmation received. Action cancelled.")
        return False

    normalized = answer.strip().lower()

    if normalized in YES_WORDS:
        return True

    speak("Action cancelled.")
    return False


# -------------------------------------------------------------------
# JSON storage helpers
# -------------------------------------------------------------------


def read_json_file(path: Path, default: Any) -> Any:
    """Read JSON safely and return default on missing or invalid data."""
    if not path.exists():
        return default

    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return data
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not read JSON file %s: %s", path, error)
        return default


def atomic_write_json(path: Path, data: Any) -> None:
    """
    Write JSON atomically: write to a temporary file, then replace original.
    This reduces corruption risk if the process stops during a write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    temp_name = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            prefix=f"{path.stem}_",
            suffix=".tmp",
        ) as temp_file:
            temp_file.write(serialized)
            temp_name = temp_file.name

        os.replace(temp_name, path)

    except OSError as error:
        logger.error("Could not save %s: %s", path, error)
        raise

    finally:
        if temp_name and os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass


# -------------------------------------------------------------------
# Reminder management
# -------------------------------------------------------------------


def load_reminders() -> list[dict[str, Any]]:
    """Load and validate reminder records."""
    reminders = read_json_file(REMINDERS_FILE, [])

    if not isinstance(reminders, list):
        logger.warning("Reminder file did not contain a list. Resetting.")
        return []

    return [item for item in reminders if isinstance(item, dict)]


def save_reminders(reminders: list[dict[str, Any]]) -> None:
    """Persist reminders safely."""
    atomic_write_json(REMINDERS_FILE, reminders)


def next_reminder_id(reminders: list[dict[str, Any]]) -> int:
    """Return a stable next reminder ID."""
    existing_ids = [
        item.get("id", 0)
        for item in reminders
        if isinstance(item.get("id"), int)
    ]
    return max(existing_ids, default=0) + 1


def parse_due_date(value: str) -> Optional[str]:
    """
    Accept an ISO local date/time format:
        YYYY-MM-DD HH:MM
        YYYY-MM-DDTHH:MM
    """
    value = value.strip()

    if not value:
        return None

    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
        try:
            return dt.datetime.strptime(value, fmt).isoformat(timespec="minutes")
        except ValueError:
            continue

    return None


def add_reminder() -> None:
    """Create a reminder, optionally with a due date."""
    text = listen("What should I remind you about?", normalize=False)

    if not text:
        speak("No reminder text was provided.")
        return

    due_input = listen(
        "Optional: say or type a due date as year month day and time, "
        "for example 2026-09-01 14:30. Otherwise say skip.",
        normalize=False,
    )

    due_at = None
    if due_input and due_input.strip().lower() not in {"skip", "none", "no"}:
        due_at = parse_due_date(due_input)

        if due_at is None:
            speak(
                "I could not understand that date. "
                "The reminder will be saved without a due date."
            )

    reminders = load_reminders()
    reminder = {
        "id": next_reminder_id(reminders),
        "text": text.strip(),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "due_at": due_at,
        "done": False,
        "completed_at": None,
    }

    reminders.append(reminder)
    save_reminders(reminders)

    if due_at:
        speak(f"Reminder {reminder['id']} added for {due_at}.")
    else:
        speak(f"Reminder {reminder['id']} added.")


def format_reminder(reminder: dict[str, Any]) -> str:
    """Create a readable reminder line."""
    reminder_id = reminder.get("id", "?")
    text = reminder.get("text", "Untitled reminder")
    status = "done" if reminder.get("done") else "pending"
    due_at = reminder.get("due_at")

    if due_at:
        return f"Reminder {reminder_id}: {text}. Status: {status}. Due: {due_at}."

    return f"Reminder {reminder_id}: {text}. Status: {status}."


def list_reminders(include_done: bool = False) -> None:
    """Read pending reminders, or all reminders on request."""
    reminders = load_reminders()

    if not include_done:
        reminders = [item for item in reminders if not item.get("done")]

    if not reminders:
        speak("There are no matching reminders.")
        return

    reminders.sort(key=lambda item: (item.get("done", False), item.get("id", 0)))

    speak(f"You have {len(reminders)} reminder{'s' if len(reminders) != 1 else ''}.")
    for reminder in reminders:
        speak(format_reminder(reminder))


def check_due_reminders() -> None:
    """Announce overdue or due pending reminders."""
    now = dt.datetime.now()
    reminders = load_reminders()
    due_items = []

    for reminder in reminders:
        if reminder.get("done") or not reminder.get("due_at"):
            continue

        try:
            due_time = dt.datetime.fromisoformat(reminder["due_at"])
            if due_time <= now:
                due_items.append(reminder)
        except (TypeError, ValueError):
            logger.warning("Invalid reminder due date: %s", reminder)

    if not due_items:
        return

    speak(f"You have {len(due_items)} due reminder{'s' if len(due_items) != 1 else ''}.")
    for reminder in due_items:
        speak(format_reminder(reminder))


def ask_for_reminder_id(action: str) -> Optional[int]:
    """Request a numeric reminder identifier."""
    answer = listen(f"Which reminder number should I {action}?")

    if not answer:
        return None

    match = re.search(r"\d+", answer)
    if not match:
        speak("I need a numeric reminder ID.")
        return None

    return int(match.group())


def complete_reminder() -> None:
    """Mark a reminder as completed."""
    reminder_id = ask_for_reminder_id("mark as done")
    if reminder_id is None:
        return

    reminders = load_reminders()

    for reminder in reminders:
        if reminder.get("id") == reminder_id:
            if reminder.get("done"):
                speak("That reminder is already completed.")
                return

            reminder["done"] = True
            reminder["completed_at"] = dt.datetime.now().isoformat(timespec="seconds")
            save_reminders(reminders)
            speak(f"Reminder {reminder_id} marked as done.")
            return

    speak("I could not find that reminder.")


def delete_reminder() -> None:
    """Delete a reminder after confirmation."""
    reminder_id = ask_for_reminder_id("delete")
    if reminder_id is None:
        return

    reminders = load_reminders()
    selected = next(
        (item for item in reminders if item.get("id") == reminder_id),
        None,
    )

    if selected is None:
        speak("I could not find that reminder.")
        return

    if not confirm(f"permanently delete reminder {reminder_id}: {selected.get('text', '')}"):
        return

    reminders = [item for item in reminders if item.get("id") != reminder_id]
    save_reminders(reminders)
    speak(f"Reminder {reminder_id} deleted.")


# -------------------------------------------------------------------
# Browser and public web-page scanning
# -------------------------------------------------------------------


def normalize_url(raw_url: str) -> Optional[str]:
    """Add https scheme when omitted and reject malformed URLs."""
    value = raw_url.strip()

    if not value:
        return None

    if not value.startswith(("http://", "https://")):
        value = f"https://{value}"

    parsed = urlparse(value)

    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None

    if parsed.username or parsed.password:
        return None

    return value


def is_public_hostname(hostname: Optional[str]) -> bool:
    """
    Reject localhost and literal private, loopback, link-local, multicast,
    reserved, or unspecified IP addresses.

    DNS hostnames are allowed because resolving DNS safely and consistently is
    environment dependent; redirects are validated again before processing.
    """
    if not hostname:
        return False

    normalized = hostname.rstrip(".").lower()

    if normalized in {"localhost", "localhost.localdomain"}:
        return False

    try:
        address = ipaddress.ip_address(normalized)
        return not any(
            [
                address.is_private,
                address.is_loopback,
                address.is_link_local,
                address.is_multicast,
                address.is_reserved,
                address.is_unspecified,
            ]
        )
    except ValueError:
        return True


def valid_public_http_url(url: str) -> bool:
    """Validate that a URL is syntactically public-facing."""
    try:
        parsed = urlparse(url)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and is_public_hostname(parsed.hostname)
        )
    except ValueError:
        return False


def open_website(url: str, preface: Optional[str] = None) -> None:
    """Open an approved HTTP/HTTPS URL in the default browser."""
    normalized = normalize_url(url)

    if not normalized or not valid_public_http_url(normalized):
        speak("That is not a valid public HTTP or HTTPS website.")
        return

    if preface:
        speak(preface)

    try:
        opened = webbrowser.open_new_tab(normalized)
        if opened:
            speak("Website opened in your browser.")
        else:
            speak("I could not open the browser automatically.")
    except Exception as error:
        logger.warning("Browser open failed: %s", error)
        speak("I could not open that website.")


def open_custom_website() -> None:
    """Ask for a public site and open it."""
    url = listen("Please say or type the website address.", normalize=False)

    if not url:
        speak("No website was provided.")
        return

    open_website(url)


def scan_web_page() -> Optional[dict[str, Any]]:
    """
    Fetch only a user-supplied public page, with size and redirect checks.
    It reports basic page metadata and does not perform security exploitation.
    """
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        speak("Web scanning needs requests and beautifulsoup4.")
        return None

    raw_url = listen("Please say or type the public website URL.", normalize=False)
    if not raw_url:
        return None

    url = normalize_url(raw_url)

    if not url or not valid_public_http_url(url):
        speak("That is not a valid public website URL.")
        return None

    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Jarvis-Kali-Assistant/2.0"},
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
            stream=True,
        )

        final_url = response.url
        if not valid_public_http_url(final_url):
            response.close()
            speak("The website redirected to a blocked address.")
            return None

        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_PAGE_BYTES:
            response.close()
            speak("The page is too large to scan safely.")
            return None

        chunks = []
        total_size = 0

        for chunk in response.iter_content(chunk_size=16_384):
            if not chunk:
                continue

            total_size += len(chunk)

            if total_size > MAX_PAGE_BYTES:
                response.close()
                speak("The page exceeded the safe scan size.")
                return None

            chunks.append(chunk)

        response.close()
        response.raise_for_status()

        content = b"".join(chunks)
        encoding = response.encoding or "utf-8"
        html = content.decode(encoding, errors="replace")

        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else "No title"

        links = [
            anchor.get("href")
            for anchor in soup.select("a[href]")
            if anchor.get("href")
        ]
        images = [
            image.get("src")
            for image in soup.select("img[src]")
            if image.get("src")
        ]

        text_preview = soup.get_text(" ", strip=True)[:500]

        result = {
            "url": final_url,
            "title": title,
            "link_count": len(links),
            "image_count": len(images),
            "preview": text_preview,
        }

        logger.info(
            "Scanned page title=%r links=%d images=%d url=%s",
            title,
            len(links),
            len(images),
            final_url,
        )

        speak(
            f"Page title: {title}. "
            f"I found {len(links)} links and {len(images)} images."
        )
        return result

    except requests.RequestException as error:
        logger.warning("Web scan request failed: %s", error)
        speak("I could not retrieve that website.")
    except Exception as error:
        logger.exception("Web scan failed: %s", error)
        speak("I could not scan that website safely.")

    return None


# -------------------------------------------------------------------
# Optional SMTP email
# -------------------------------------------------------------------


def get_smtp_config() -> Optional[dict[str, Any]]:
    """
    Read SMTP settings only from environment variables.
    Do not hard-code passwords inside this source file.
    """
    host = os.getenv("JARVIS_SMTP_HOST", "").strip()
    user = os.getenv("JARVIS_SMTP_USER", "").strip()
    password = os.getenv("JARVIS_SMTP_PASSWORD", "")
    sender = os.getenv("JARVIS_SMTP_FROM", user).strip()

    try:
        port = int(os.getenv("JARVIS_SMTP_PORT", "465"))
    except ValueError:
        port = 465

    if not all([host, user, password, sender]):
        return None

    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "sender": sender,
    }


def looks_like_email(address: str) -> bool:
    """Basic email address format check."""
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", address.strip()))


def send_email_interactive() -> None:
    """Collect, preview, confirm, then send an email through configured SMTP."""
    config = get_smtp_config()

    if config is None:
        speak(
            "Email is not configured. Set JARVIS_SMTP_HOST, JARVIS_SMTP_PORT, "
            "JARVIS_SMTP_USER, and JARVIS_SMTP_PASSWORD environment variables."
        )
        return

    recipient = listen("What is the recipient email address?", normalize=False)
    if not recipient or not looks_like_email(recipient):
        speak("That does not look like a valid email address.")
        return

    subject = listen("What is the email subject?", normalize=False)
    if not subject:
        speak("An email subject is required.")
        return

    body = listen("What should the email say?", normalize=False)
    if not body:
        speak("An email message is required.")
        return

    speak(
        f"Email preview. To: {recipient}. Subject: {subject}. "
        f"Message: {body}"
    )

    if not confirm(f"send this email to {recipient}"):
        return

    message = EmailMessage()
    message["From"] = config["sender"]
    message["To"] = recipient.strip()
    message["Subject"] = subject.strip()
    message.set_content(body.strip())

    try:
        if config["port"] == 465:
            with smtplib.SMTP_SSL(
                config["host"],
                config["port"],
                timeout=20,
            ) as server:
                server.login(config["user"], config["password"])
                server.send_message(message)
        else:
            with smtplib.SMTP(config["host"], config["port"], timeout=20) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(config["user"], config["password"])
                server.send_message(message)

        logger.info("Email sent to %s", recipient)
        speak("Email sent successfully.")

    except smtplib.SMTPException as error:
        logger.warning("SMTP send failed: %s", error)
        speak("The email could not be sent. Check your SMTP settings.")
    except OSError as error:
        logger.warning("Network error while sending email: %s", error)
        speak("A network error prevented the email from sending.")


# -------------------------------------------------------------------
# Optional face embedding
# -------------------------------------------------------------------


def get_deepface():
    """Lazy-load DeepFace only when the face command is used."""
    global _deepface_class, _deepface_attempted

    if _deepface_attempted:
        return _deepface_class

    _deepface_attempted = True

    try:
        from deepface import DeepFace

        _deepface_class = DeepFace
        logger.info("DeepFace loaded.")
        return _deepface_class

    except ImportError:
        logger.warning("DeepFace is not installed.")
        return None
    except Exception as error:
        logger.exception("DeepFace failed to load: %s", error)
        return None


def represent_face(image_path: str = "data/test.jpg") -> Optional[list[dict[str, Any]]]:
    """
    Generate a face embedding from a user-supplied local image.

    Use this only with images you own or have explicit permission to process.
    This function does not identify a person or access a camera automatically.
    """
    path = Path(image_path)

    if not path.is_file():
        speak(f"I could not find the image file: {path}")
        return None

    deepface = get_deepface()
    if deepface is None:
        speak("DeepFace is not installed or could not start.")
        return None

    if not confirm(
        "process the selected local image for a face embedding. "
        "Only continue if you have permission"
    ):
        return None

    try:
        result = deepface.represent(
            img_path=str(path),
            model_name="Facenet512",
            enforce_detection=False,
        )
        logger.info("Face embedding generated for local image: %s", path)
        speak("Face embedding generated successfully.")
        return result

    except Exception as error:
        logger.exception("Face representation failed: %s", error)
        speak("I could not process that image.")
        return None


def face_embedding_command() -> None:
    """Request a local image path before generating an embedding."""
    image_path = listen(
        "Say or type the local image path. Press enter to use data slash test dot jpg.",
        normalize=False,
    )

    represent_face(image_path or "data/test.jpg")


# -------------------------------------------------------------------
# Commands
# -------------------------------------------------------------------


def show_help() -> None:
    """Show supported commands."""
    commands = [
        "Open Google",
        "Open YouTube",
        "Open website",
        "Scan webpage",
        "Add reminder",
        "Check reminders",
        "Show all reminders",
        "Complete reminder",
        "Delete reminder",
        "Send email",
        "Create face embedding",
        "Show logs",
        "Exit",
    ]

    speak("Available commands are:")
    for command in commands:
        print(f" - {command}")


def show_log_location() -> None:
    """Display the log file path."""
    speak(f"Your log file is located at {LOG_FILE}")


def handle_command(command: str) -> bool:
    """
    Route a command. Return False to end the main loop, otherwise True.
    More specific phrases are evaluated before broader phrases.
    """
    normalized = command.strip().lower()

    if not normalized:
        return True

    if any(word in normalized for word in EXIT_WORDS):
        speak("Goodbye.")
        return False

    if "help" in normalized or "what can you do" in normalized:
        show_help()

    elif "open google" in normalized:
        open_website("https://www.google.com", "Opening Google.")

    elif "open youtube" in normalized:
        open_website("https://www.youtube.com", "Opening YouTube.")

    elif "open website" in normalized or "open a website" in normalized:
        open_custom_website()

    elif "scan webpage" in normalized or "scan web page" in normalized:
        scan_web_page()

    elif "add reminder" in normalized or "create reminder" in normalized:
        add_reminder()

    elif "show all reminders" in normalized or "list all reminders" in normalized:
        list_reminders(include_done=True)

    elif "check reminders" in normalized or "list reminders" in normalized:
        list_reminders(include_done=False)

    elif "complete reminder" in normalized or "mark reminder done" in normalized:
        complete_reminder()

    elif "delete reminder" in normalized or "remove reminder" in normalized:
        delete_reminder()

    elif "send email" in normalized:
        send_email_interactive()

    elif "recognize face" in normalized or "face embedding" in normalized:
        face_embedding_command()

    elif "show logs" in normalized or "log location" in normalized:
        show_log_location()

    elif "play music" in normalized:
        speak("Music playback is not configured in this version.")

    else:
        speak("I did not understand that command. Say help to hear available commands.")

    return True


def main() -> None:
    """Run the assistant command loop."""
    speak(
        "Jarvis is ready. Voice input is optional; "
        "you can type commands if your microphone is unavailable."
    )

    check_due_reminders()

    while True:
        try:
            command = listen("What would you like to do?")

            if not command:
                continue

            if not handle_command(command):
                break

        except KeyboardInterrupt:
            print()
            speak("Goodbye.")
            break
        except Exception as error:
            logger.exception("Unexpected application error: %s", error)
            speak("An unexpected error occurred. Check the log file for details.")


if __name__ == "__main__":
    main()
