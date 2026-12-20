"""Family / emergency-contact alert text. Dry-run by default (writes to outbox/)."""
import json, os, urllib.parse, urllib.request
from pathlib import Path


def family_message(ticket, rider_name="the rider"):
    loc = ticket["location"]
    return (f"PraanRakshak alert: a possible crash was detected for {rider_name} at {ticket['created_at'][11:16]}. "
            f"Last location: {loc['map_link']} ({ticket['corridor']['reference']}). "
            f"A request has been sent to the highway control room. Please try calling now. "
            f"This is an automatic message and may be a false alarm.")


def send(text, outbox="outbox", telegram=False):
    """Telegram only if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set; otherwise write a file."""
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if telegram and token and chat:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        urllib.request.urlopen(url, data, timeout=10).read()
        return "telegram"
    Path(outbox).mkdir(exist_ok=True)
    n = len(list(Path(outbox).glob("*.txt")))
    (Path(outbox) / f"family_alert_{n + 1}.txt").write_text(text + "\n")
    return "file"
