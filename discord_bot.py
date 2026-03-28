import os
from dotenv import load_dotenv
load_dotenv()

import logging
import asyncio
import tempfile
import httpx
from pathlib import Path

import discord
from discord.ext import commands
from discord import app_commands

from transcriber import Transcriber

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bot")

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
WHISPER_BACKEND = os.environ.get("WHISPER_BACKEND", "groq")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
HF_MODEL = os.environ.get("HF_MODEL", "jamshidahmadov/whisper-uz")
DEFAULT_LANGUAGE = "auto"
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB

intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix="!", intents=intents)
transcriber: Transcriber = None

# Per-guild language overrides: {guild_id: language_code}
guild_language: dict[int, str] = {}


@bot.event
async def on_ready():
    global transcriber
    logger.info(f"Logged in as {bot.user} (id={bot.user.id})")
    transcriber = Transcriber(
        backend=WHISPER_BACKEND,
        openai_api_key=OPENAI_API_KEY,
        groq_api_key=GROQ_API_KEY,
        hf_model=HF_MODEL,
    )
    await transcriber.load()
    try:
        synced = await bot.tree.sync()
        logger.info(f"Synced {len(synced)} slash command(s)")
    except Exception as e:
        logger.error(f"Failed to sync commands: {e}")
    logger.info("Bot is ready.")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    handled = False
    for attachment in message.attachments:
        if _is_voice_message(attachment):
            await _handle_voice_message(message, attachment)
            handled = True
            break

    if not handled:
        snapshots = getattr(message, "message_snapshots", None) or []
        for snapshot in snapshots:
            for attachment in getattr(snapshot, "attachments", []):
                if _is_voice_message(attachment):
                    await _handle_voice_message(message, attachment)
                    handled = True
                    break
            if handled:
                break

    await bot.process_commands(message)


def _is_voice_message(attachment: discord.Attachment) -> bool:
    voice_flags = getattr(attachment, "flags", None)
    if voice_flags and (voice_flags.value & 8192):
        return True
    audio_types = {"audio/ogg", "audio/mpeg", "audio/mp4", "audio/wav", "audio/webm", "audio/flac"}
    audio_exts = {".ogg", ".mp3", ".m4a", ".wav", ".webm", ".flac", ".opus"}
    ct = (attachment.content_type or "").split(";")[0].strip()
    ext = Path(attachment.filename).suffix.lower()
    return ct in audio_types or ext in audio_exts


async def _handle_voice_message(message: discord.Message, attachment: discord.Attachment):
    if attachment.size > MAX_AUDIO_BYTES:
        await message.reply(
            "⚠️ Audio file is too large to transcribe (max 25 MB).",
            mention_author=False,
        )
        return

    lang = guild_language.get(message.guild.id if message.guild else 0, DEFAULT_LANGUAGE)
    processing_msg = await message.reply("🎙️ Transcribing…", mention_author=False)

    try:
        audio_bytes = await _download_attachment(attachment)
        suffix = Path(attachment.filename).suffix or ".ogg"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: transcriber.transcribe(tmp_path, language=None if lang == "auto" else lang),
            )
        finally:
            os.unlink(tmp_path)

        text = result.get("text", "").strip()
        detected_lang = result.get("language", "")

        if "groq" in result:
            hf_text = result.get("huggingface", "").strip()
            groq_text = result.get("groq", "").strip()
            
            final_text = hf_text if hf_text else groq_text
            
            if not final_text:
                await processing_msg.edit(content="🔇 No speech detected in this audio.")
                return
            
            embed = discord.Embed(description=final_text, color=discord.Color.blurple())
            embed.set_footer(text="Transcription")
            await processing_msg.edit(content=None, embed=embed)
        else:
            text = result.get("text", "").strip()
            if not text:
                await processing_msg.edit(content="🔇 No speech detected in this audio.")
                return
            embed = discord.Embed(description=text, color=discord.Color.blurple())
            await processing_msg.edit(content=None, embed=embed)

    except Exception as e:
        logger.exception(f"Transcription failed: {e}")
        await processing_msg.edit(content=f"❌ Transcription failed: {type(e).__name__}: {e}")


async def _download_attachment(attachment: discord.Attachment) -> bytes:
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(attachment.url)
        r.raise_for_status()
        return r.content


@bot.tree.command(name="language", description="Set the transcription language for this server")
@app_commands.describe(lang="Language code: en, uz, ru, auto (default). Use 'auto' for detection.")
@app_commands.checks.has_permissions(manage_guild=True)
async def set_language(interaction: discord.Interaction, lang: str):
    lang = lang.strip().lower()
    valid = {"auto", "en", "uz", "ru", "tr", "fr", "de", "es", "zh", "ar", "ja", "ko"}
    if lang not in valid:
        await interaction.response.send_message(
            f"❌ Unknown language `{lang}`. Valid options: {', '.join(sorted(valid))}",
            ephemeral=True,
        )
        return
    guild_id = interaction.guild_id or 0
    guild_language[guild_id] = lang
    label = "auto-detect" if lang == "auto" else lang.upper()
    await interaction.response.send_message(
        f"✅ Transcription language set to **{label}** for this server.",
        ephemeral=True,
    )


@bot.tree.command(name="transcribe", description="Manually transcribe an audio file")
@app_commands.describe(url="Direct URL to an audio file")
async def manual_transcribe(interaction: discord.Interaction, url: str = None):
    await interaction.response.defer(thinking=True)

    if not url:
        await interaction.followup.send("❌ Please provide a URL to an audio file.")
        return

    lang = guild_language.get(interaction.guild_id or 0, DEFAULT_LANGUAGE)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(url)
            r.raise_for_status()
            audio_bytes = r.content

        suffix = Path(url.split("?")[0]).suffix or ".ogg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: transcriber.transcribe(tmp_path, language=None if lang == "auto" else lang),
            )
        finally:
            os.unlink(tmp_path)

        text = result.get("text", "").strip()
        detected_lang = result.get("language", "")
        if not text:
            await interaction.followup.send("🔇 No speech detected.")
            return

        embed = discord.Embed(description=text, color=discord.Color.blurple())
        embed.set_footer(text=f"Transcription{' · ' + detected_lang.upper() if detected_lang else ''}")
        await interaction.followup.send(embed=embed)

    except Exception as e:
        logger.exception(e)
        await interaction.followup.send(f"❌ Error: {e}")


@bot.tree.command(name="ping", description="Check if the bot is alive")
async def ping(interaction: discord.Interaction):
    await interaction.response.send_message(
        f"🏓 Pong! Latency: {round(bot.latency * 1000)}ms", ephemeral=True
    )


if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)
