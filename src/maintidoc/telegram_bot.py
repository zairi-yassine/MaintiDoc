"""Je relie Telegram directement à l'agent MaintiDoc.

Le bot reçoit la question, appelle agent_service, puis affiche les
boutons d'approbation. Le token et les utilisateurs autorisés restent
dans le fichier .env local.
"""

import asyncio
import os
import uuid
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from dotenv import load_dotenv

from maintidoc.agent_service import resume_agent, run_agent
from maintidoc.documents import load_pdf_documents, sha256
from maintidoc.vectorstores import index_image_records, index_text_documents

ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = ROOT / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"

load_dotenv(ROOT / ".env")

# Je garde une session par conversation Telegram. Le checkpointer permet
# de reprendre le graphe après le clic Approuver ou Refuser.
sessions = {}
documents = []
images = []
document_sha = ""


def allowed_user_ids() -> set[int]:
    raw = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")
    return {int(value.strip()) for value in raw.split(",") if value.strip()}


def is_allowed(user_id: int) -> bool:
    return user_id in allowed_user_ids()


def approval_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Approuver", callback_data="ticket:approve"),
                InlineKeyboardButton(text="Refuser", callback_data="ticket:refuse"),
            ]
        ]
    )


async def send_long(message: Message, text: str) -> None:
    # Telegram limite un message à 4096 caractères.
    for start in range(0, len(text), 3900):
        await message.answer(text[start : start + 3900])


async def send_result(message: Message, chat_id: int, result: dict) -> None:
    interrupts = result.get("__interrupt__") or []
    if interrupts:
        payload = interrupts[0].value
        await message.answer(
            "Approbation humaine requise\n\n"
            f"Équipement : {payload.get('equipment_id', '')}\n"
            f"Titre : {payload.get('title', '')}\n"
            f"Description : {payload.get('description', '')}",
            reply_markup=approval_keyboard(),
        )
        return

    messages = result.get("messages", [])
    final_messages = [
        item
        for item in messages
        if type(item).__name__ == "AIMessage" and str(item.content).strip()
    ]
    sessions.pop(chat_id, None)
    if final_messages:
        await send_long(message, str(final_messages[-1].content))
    else:
        await message.answer("L'agent n'a pas produit de réponse finale.")


async def start(message: Message) -> None:
    user_id = message.from_user.id
    if not is_allowed(user_id):
        await message.answer(
            "Accès non autorisé.\n"
            f"Ton identifiant Telegram est : {user_id}\n"
            "Ajoute-le dans TELEGRAM_ALLOWED_USER_IDS du fichier .env local."
        )
        return
    await message.answer(
        "MaintiDoc est prêt.\n\n"
        "Exemple : Le voyant orange est allumé sur SAN-LAB-2000. "
        "Cherche dans le manuel, consulte l'historique et les tickets ouverts, "
        "puis prépare un ticket si nécessaire."
    )


async def cancel(message: Message) -> None:
    sessions.pop(message.chat.id, None)
    await message.answer("Conversation agent annulée.")


async def ask_agent(message: Message) -> None:
    if not is_allowed(message.from_user.id):
        await message.answer("Accès non autorisé.")
        return
    if message.chat.id in sessions:
        await message.answer("Un ticket attend déjà ton approbation. Approuve, refuse ou envoie /cancel.")
        return

    question = (message.text or "").strip()
    prompt = (
        f"{question}\n"
        "Appelle search_maintidoc, get_equipment_history et get_open_tickets. "
        "Appelle create_ticket seulement si la demande décrit un incident ou demande "
        "explicitement un ticket. Pour create_ticket, mets approval_token à une chaîne vide."
    )
    thread_id = f"telegram-{message.chat.id}-{uuid.uuid4().hex[:8]}"
    await message.answer("Je consulte le manuel, l'historique et les tickets…")
    try:
        result, checkpointer = await run_agent(
            prompt,
            documents,
            images,
            document_sha,
            thread_id,
        )
    except Exception as error:
        await message.answer(
            f"Agent inaccessible : {type(error).__name__}: {error}\n"
            "Vérifie que le serveur MCP tourne : uv run python -m maintidoc.mcp_server"
        )
        return

    sessions[message.chat.id] = {
        "thread_id": thread_id,
        "checkpointer": checkpointer,
    }
    await send_result(message, message.chat.id, result)


async def decide_ticket(callback: CallbackQuery) -> None:
    if not is_allowed(callback.from_user.id):
        await callback.answer("Accès non autorisé.", show_alert=True)
        return

    session = sessions.get(callback.message.chat.id)
    if not session:
        await callback.answer("Aucun ticket en attente.", show_alert=True)
        return

    approved = callback.data == "ticket:approve"
    await callback.answer("Décision reçue.")
    await callback.message.edit_reply_markup(reply_markup=None)
    try:
        result = await resume_agent(
            approved,
            documents,
            images,
            document_sha,
            session["thread_id"],
            session["checkpointer"],
        )
    except Exception as error:
        await callback.message.answer(
            f"Reprise impossible : {type(error).__name__}: {error}\n"
            "Vérifie que le serveur MCP tourne : uv run python -m maintidoc.mcp_server"
        )
        return
    await send_result(callback.message, callback.message.chat.id, result)


async def main() -> None:
    global documents, images, document_sha

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN absent. Crée le bot avec BotFather, "
            "puis mets le token dans le fichier .env local."
        )
    if not PDF_PATH.exists():
        raise SystemExit(f"Manuel introuvable : {PDF_PATH}")

    pdf_bytes = PDF_PATH.read_bytes()
    document_sha = sha256(pdf_bytes)
    documents, images = load_pdf_documents(pdf_bytes, PDF_PATH.name)
    print("Index texte :", index_text_documents(documents, document_sha))
    if images:
        print("Index images :", index_image_records(images, document_sha))

    dispatcher = Dispatcher()
    dispatcher.message.register(start, CommandStart())
    dispatcher.message.register(cancel, Command("cancel"))
    dispatcher.message.register(ask_agent, F.text)
    dispatcher.callback_query.register(
        decide_ticket,
        F.data.in_({"ticket:approve", "ticket:refuse"}),
    )

    bot = Bot(token)
    print("Bot Telegram MaintiDoc démarré.")
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
