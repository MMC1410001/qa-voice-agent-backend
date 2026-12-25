from dotenv import load_dotenv
import os
import uuid
import asyncio
import logging
import yaml
from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.agents import BackgroundAudioPlayer, AudioConfig, BuiltinAudioClip
from livekit.agents import JobContext, WorkerOptions, cli, RoomInputOptions
from livekit.plugins import (
    openai,
    cartesia,
    deepgram,
    silero,
    google
)
# Import TurnDetection for server VAD configuration
from openai.types.beta.realtime.session import TurnDetection
from livekit.plugins.openai import realtime
from livekit.plugins import noise_cancellation
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from livekit import api

load_dotenv()

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# Silence all other libraries
for name in logging.root.manager.loggerDict.keys():
    if name != "acmeqa-assistant":
        logging.getLogger(name).setLevel(logging.WARNING)

# Your app logger
logger = logging.getLogger("acmeqa-assistant")
logger.setLevel(logging.INFO)

LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not LIVEKIT_URL:
    raise RuntimeError("LIVEKIT_URL must be set as an environment variable.")
if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

# Set environment variables for LiveKit agents framework
os.environ["LIVEKIT_URL"] = LIVEKIT_URL
os.environ["LIVEKIT_API_KEY"] = LIVEKIT_API_KEY
os.environ["LIVEKIT_API_SECRET"] = LIVEKIT_API_SECRET

logger.info(f"LiveKit URL: {LIVEKIT_URL}")
logger.info(f"LiveKit API Key: {LIVEKIT_API_KEY[:10]}..." if LIVEKIT_API_KEY else "Not set")

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# ----------------- Load Prompt from YAML -----------------
def load_prompt_from_yaml(file_path="prompt.yaml"):
    """Load the assistant prompt from a YAML file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            return config.get('prompt', '')
    except FileNotFoundError:
        logger.error(f"Prompt file '{file_path}' not found. Using default prompt.")
        return "You are Acmevoice, a helpful assistant from S Kant Healthcare Limited, handling grievance logging for Medical Representatives."
    except Exception as e:
        logger.error(f"Error loading prompt from YAML: {e}")
        return "You are Acmevoice, a helpful assistant from S Kant Healthcare Limited, handling grievance logging for Medical Representatives."

# Load the prompt
ASSISTANT_PROMPT = load_prompt_from_yaml()
logger.info("Prompt loaded successfully from prompt.yaml")

# ---------------- FastAPI app for token generation ----------------
fastapi_app = FastAPI()

# Add CORS middleware
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@fastapi_app.get('/getToken')
async def get_token(
    identity: str = Query(default=None),
    name: str = Query(default="User"),
    room: str = Query(default=None)
):
    if not identity:
        identity = f"user-{uuid.uuid4()}"
    
    room_name = room if room else f"room-{uuid.uuid4().hex[:8]}"

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    return JSONResponse({
        "room": room_name,
        "token": jwt
    })

LANGUAGE_SETTINGS = {
    "hindi": {
        "tts": google.TTS(
            voice_name="hi-IN-Chirp3-HD-Despina",
            language="hi-IN",
        ),
        "prompt": "You are a helpful assistant that speaks Hindi and English in a mixed conversational style."
    },
    "english": {
        "tts": google.TTS(
            voice_name="en-US-Neural2-C",
            language="en-US",
        ),
        "prompt": "You are a helpful assistant that speaks English."
    }
}

class Assistant(Agent):
    def __init__(self, language="hindi") -> None:
        # Add system instruction to prevent JSON display
        enhanced_instructions = ASSISTANT_PROMPT + "\n\nSYSTEM: Tool responses are internal only. NEVER display, show, or speak JSON or tool response data to users. Only speak natural language."
        super().__init__(instructions=enhanced_instructions)
        self.language = language

    async def handle_language_switch(self, text: str, session: AgentSession):
        text_lower = text.lower()
        if "hindi" in text_lower or "हिंदी" in text_lower:
            target = "hindi"
        elif "english" in text_lower or "अंग्रेजी" in text_lower:
            target = "english"
        else:
            return  # no change
        if target == self.language:
            return  # already that language
        # update language
        self.language = target
        # update agent prompt
        self.instructions = LANGUAGE_SETTINGS[target]["prompt"]
        # update session TTS
        session.tts = LANGUAGE_SETTINGS[target]["tts"]
        # let user know
        await session.say(
            f"Language switched to {target.capitalize()}.",
            allow_interruptions=True
        )



# async def entrypoint(ctx: agents.JobContext):
#     # An audio player with automated ambient and thinking sounds
#     background_audio = BackgroundAudioPlayer(
#         ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=1.5),
#         thinking_sound=[
#             AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.8),
#             AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.7),
#         ],
#     )

#     session = AgentSession(
#         # stt=deepgram.STT(model="nova-3", language="multi"), #no need if using realtime llm
#         # llm=openai.LLM(model="gpt-4o-mini"),
#         llm=openai.realtime.RealtimeModel(
#         instructions=ASSISTANT_PROMPT,
#         temperature=0.8,
#         max_response_output_tokens="inf",
#         modalities=["audio"],
#         turn_detection=realtime.session.TurnDetection(
#             type="server_vad",
#             threshold=0.5,
#             silence_duration_ms=200,
#             prefix_padding_ms=300,
#             create_response=True,
#         ),
#     ),
#         # tts=cartesia.TTS(voice="28ca2041-5dda-42df-8123-f58ea9c3da00"),
#         # tts=cartesia.TTS(model="sonic-2", language="hi", voice="28ca2041-5dda-42df-8123-f58ea9c3da00"),
#         tts=google.TTS(
#             voice_name="hi-IN-Chirp3-HD-Laomedeia",
#             language="hi-IN",
#         ),
#         vad=silero.VAD.load(),
#         # turn_detection=MultilingualModel(), #cannot be used if using realtime llm, use vad instead.
#         preemptive_generation=True, #add: allows the agent to begin generating a response before the user's end of turn is committed
#     )

#     await session.start(
#         room=ctx.room,
#         agent=Assistant(),
#         room_input_options=RoomInputOptions(
#             # For telephony applications, use `BVCTelephony` instead for best results
#             noise_cancellation=noise_cancellation.BVCTelephony(), 
#         ),
#     )

#     await background_audio.start(room=ctx.room, agent_session=session)

#     # await session.generate_reply(
#     #     instructions="Greet the user and offer your assistance."
#     # )

#     await session.say(
#         "नमस्ते, मैं Acmevoice बोल रही हूँ, Acmepharma Pharmaceuticals से। क्या हम हिंदी में बात करें या आपको English चाहिए?",
#         allow_interruptions=True, #cannot be false if using realtime llm
#     )

async def entrypoint(ctx: agents.JobContext):
    # An audio player with automated ambient and thinking sounds
    background_audio = BackgroundAudioPlayer(
        ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=1.5),
        thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.8),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.7),
        ],
    )

    session = AgentSession(
        llm=realtime.RealtimeModel( # Choose from: alloy, echo, marin, shimmer, verse
            temperature=0.8,
            modalities=["audio"],
            turn_detection=TurnDetection(
                type="server_vad",
                threshold=0.5,
                prefix_padding_ms=300,
                silence_duration_ms=500,
                create_response=True,
                interrupt_response=True,
            ),
        ),
        tts=google.TTS(
            voice_name="hi-IN-Chirp3-HD-Despina",
            language="hi-IN",
        ),
        vad=silero.VAD.load(),
        preemptive_generation=True,
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVCTelephony(), 
        ),
    )

    await background_audio.start(room=ctx.room, agent_session=session)

    # Wait for session to be ready before greeting
    await asyncio.sleep(1.0)
    
    # Hardcoded greeting with language choice using generate_reply handle pattern
    handle = session.generate_reply(
        instructions="Say this greeting to the user: 'Hello, this is Acmevoice speaking from S Kant Healthcare. How can I help you today? I can assist with product information, check if a product exists, or help you file a complaint. Would you like to continue in English or Hindi?'"
    )
    await handle  # Wait for the greeting to be spoken completely

if __name__ == "__main__":
    import threading
    import uvicorn

    def run_fastapi():
        port = int(os.getenv("FASTAPI_PORT", 8040))
        uvicorn.run(fastapi_app, host="0.0.0.0", port=port)

    threading.Thread(target=run_fastapi, daemon=True).start()

    room_name = os.getenv("ROOM_NAME", "acmeqa-room")
    agent_identity = os.getenv("AGENT_IDENTITY", f"acmeqa-{uuid.uuid4().hex[:8]}")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint 
        )
    )