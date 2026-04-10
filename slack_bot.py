import os
import logging
from pathlib import Path

from dotenv import load_dotenv
import certifi
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from rag import answer_question


def extract_question_text(mention_text: str) -> str:
    """
    Slack sends mention text like: "<@U07...> hello there"
    We want to strip the leading "<@...>" so we keep just the user's question.
    """
    text = (mention_text or "").strip()
    if text.startswith("<@") and ">" in text:
        text = text.split(">", 1)[1]
    return text.strip()


def main() -> None:
    """
    Minimal Slack Bolt bot using Socket Mode.

    What it does:
    - Connects to Slack using SLACK_APP_TOKEN (xapp-...) via websockets (Socket Mode)
    - Uses SLACK_BOT_TOKEN (xoxb-...) to call Web API methods like chat.postMessage
    - Listens for @mentions (app_mention event) and replies in a thread
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # --- Why this exists (plain English) ---
    # Slack is contacted over HTTPS (encrypted). Your computer must verify Slack's certificate
    # using a set of trusted "Certificate Authority" (CA) certificates.
    #
    # Some macOS + Python installs end up missing a usable CA bundle, causing:
    #   SSL: CERTIFICATE_VERIFY_FAILED (unable to get local issuer certificate)
    #
    # Fix: point Python's SSL verification at certifi's CA bundle (a standard curated list).
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

    # Load .env from the same folder as this file (more predictable than relying on current working directory).
    # If .env isn't readable, that's OK: you can still provide env vars via your shell.
    env_path = Path(__file__).with_name(".env")
    try:
        load_dotenv(dotenv_path=env_path)
    except PermissionError:
        logging.warning("Could not read %s (permission denied). Falling back to existing environment variables.", env_path)

    bot_token = os.getenv("SLACK_BOT_TOKEN")
    app_token = os.getenv("SLACK_APP_TOKEN")

    if not bot_token or not app_token:
        raise RuntimeError(
            "Missing Slack env vars. Set SLACK_BOT_TOKEN (xoxb-...) and SLACK_APP_TOKEN (xapp-...) in your .env"
        )

    if not bot_token.startswith("xoxb-"):
        logging.warning("SLACK_BOT_TOKEN doesn't start with 'xoxb-'. Double-check you copied the Bot User OAuth Token.")
    if not app_token.startswith("xapp-"):
        logging.warning("SLACK_APP_TOKEN doesn't start with 'xapp-'. Double-check you copied the App-Level Token.")

    app = App(token=bot_token)

    @app.event("app_mention")
    def handle_app_mention(event, say):
        # event payload includes: text, user, channel, ts, etc.
        text = (event.get("text") or "").strip()
        user = event.get("user")
        channel = event.get("channel")
        message_ts = event.get("ts")

        logging.info(
            "Received app_mention from user=%s channel=%s ts=%s text=%r",
            user,
            channel,
            message_ts,
            text,
        )

        question = extract_question_text(text)
        reply = f"Hi <@{user}>!\n\n{answer_question(question)}"

        # Reply in a thread (keeps the channel clean).
        say(text=reply, thread_ts=message_ts)

    logging.info("Starting Socket Mode connection (WebSocket) to Slack...")
    SocketModeHandler(app, app_token).start()


if __name__ == "__main__":
    main()


