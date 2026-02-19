import asyncio
import logging
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor

from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart
from dotenv import load_dotenv
from groq import AsyncGroq
import static_ffmpeg

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Check for tokens
if not TELEGRAM_TOKEN or not GROQ_API_KEY:
    logger.error("Please set TELEGRAM_TOKEN and GROQ_API_KEY in .env file")
    sys.exit(1)

# Initialize Bot and Dispatcher
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

# Initialize Groq Client
groq_client = AsyncGroq(api_key=GROQ_API_KEY)

# Thread pool executor for blocking operations like file conversion
executor = ThreadPoolExecutor()

# Add ffmpeg to path
static_ffmpeg.add_paths()


def convert_audio(input_file: str, output_file: str):
    """
    Convert audio file to mp3 format using ffmpeg via subprocess.
    Run this in a separate thread to avoid blocking the async loop.
    """
    try:
        # Construct ffmpeg command
        # -i input_file
        # -map 0:a (select audio stream)
        # -acodec libmp3lame (mp3 codec)
        # -q:a 2 (quality setting, varies 0-9 where 0 is best)
        # -y (overwrite output file)
        # However, a simple conversion works too:
        command = ["ffmpeg", "-y", "-i", input_file, output_file]
        
        # Run the command
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info(f"Successfully converted {input_file} to {output_file}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error converting audio: {e}")
        raise
    except FileNotFoundError:
        logger.error("ffmpeg not found, make sure it is installed or static-ffmpeg is working.")
        raise

@dp.message(CommandStart())
async def command_start_handler(message: types.Message):
    """
    Handler for the /start command.
    """
    await message.answer(
        "Hello! I am your Voice-to-Text bot.\n"
        "Send me a voice message, and I will transcribe it for you using the Groq API (Whisper).\n"
        "I can detect multiple languages, including Russian and Ukrainian!"
    )

@dp.message(F.voice)
async def handle_voice_message(message: types.Message):
    """
    Handler for voice messages.
    """
    voice = message.voice
    file_id = voice.file_id
    unique_id = voice.file_unique_id
    
    # Define temporary file paths
    # Using unique_id ensures no collisions
    temp_ogg = f"voice_{unique_id}.ogg"
    temp_mp3 = f"voice_{unique_id}.mp3"
    
    status_msg = await message.reply("Processing your voice message... ⏳")

    try:
        # Download the voice file
        # get_file retrieves file path info
        file_info = await bot.get_file(file_id)
        
        # Download file to local storage
        await bot.download_file(file_info.file_path, destination=temp_ogg)
        
        # Convert .ogg to .mp3 (blocking operation, run in executor)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(executor, convert_audio, temp_ogg, temp_mp3)
        
        # Transcribe with Groq API
        with open(temp_mp3, "rb") as audio_file:
            # Whisper Large V3 supports auto-detection of language
            transcription = await groq_client.audio.transcriptions.create(
                file=(temp_mp3, audio_file.read()),
                model="whisper-large-v3",
                prompt="Привіт! Как дела? Я з Херсона, зараз працюю над проектом на Debian. Треба задеплоїти код на Vercel, подивитись логи та встановити fastfetch. Все окей, кажи як є, без перекладу.",
                response_format="json", # json includes text
                language=None, # Auto-detect
                temperature=0.0 # Deterministic output
            )
        
        transcribed_text = transcription.text
        
        # Send transcription back to user
        if transcribed_text:
            await message.reply(f"📝 Transcription:\n\n{transcribed_text}")
        else:
            await message.reply("Could not transcribe the audio. It might be empty or unclear.")
            
    except Exception as e:
        logger.error(f"Error processing voice message: {e}", exc_info=True)
        await message.reply("An error occurred while processing your voice message. Please try again later.")
        
    finally:
        # Cleanup temporary files
        if os.path.exists(temp_ogg):
            try:
                os.remove(temp_ogg)
            except OSError:
                pass
        if os.path.exists(temp_mp3):
            try:
                os.remove(temp_mp3)
            except OSError:
                pass
        
        # Delete status message
        try:
            await status_msg.delete()
        except:
            pass

async def main():
    logger.info("Starting bot...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot stopped!")
