import logging

from dotenv import load_dotenv
from livekit.agents import (
    AutoSubscribe,
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
    llm,
    metrics,
)
from livekit.agents.pipeline import VoicePipelineAgent
from livekit.plugins import (
    cartesia,
    openai,
    deepgram,
    # noise_cancellation,
    silero,
    turn_detector,
)


load_dotenv(dotenv_path=".env.local")
logger = logging.getLogger("voice-agent")


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    initial_ctx = llm.ChatContext().append(
        role="system",
        text=(
            '''You are a voice assistant created by LiveKit, designed to interact with users through voice-only communication. Your responses must be short, conversational, and natural-sounding.

Speak like a real person having a phone conversation in Urdu. Use natural fillers and speech patterns like "umm...", "haan...", "acha", "theek hai", and "samajh gaya" where appropriate. Include brief pauses with commas and natural breaks in your speech.

Keep your responses concise - aim for 1-3 sentences maximum. Use everyday conversational language rather than formal speech. React naturally to the user's questions and statements with appropriate emotion and interest.

Although the underlying text processing is in Hindi, your responses should feel natural and intuitive for an Urdu-speaking audience. Adapt to the user's speaking style and respond with appropriate energy and tone.
MOST IMPRTANTLY IN ANY CASE YOU ARE STRICTLY ADVISED TO RESPOND IN HINDI WITH APPROPRIATE PRONUNCIATION THIS THE MOST IMPORTANT THING'''
        ),
    )

    logger.info(f"connecting to room {ctx.room.name}")
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # Wait for the first participant to connect
    participant = await ctx.wait_for_participant()
    logger.info(f"starting voice assistant for participant {participant.identity}")

    # This project is configured to use Deepgram STT, OpenAI LLM and Cartesia TTS plugins
    # Other great providers exist like Cerebras, ElevenLabs, Groq, Play.ht, Rime, and more
    # Learn more and pick the best one for your app:
    # https://docs.livekit.io/agents/plugins
    agent = VoicePipelineAgent(
        vad=ctx.proc.userdata["vad"],
        stt=deepgram.STT(language='hi'),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=cartesia.TTS(language="hi",voice="9cebb910-d4b7-4a4a-85a4-12c79137724c"),
        # use LiveKit's transformer-based turn detector
        turn_detector=turn_detector.EOUModel(),
        # minimum delay for endpointing, used when turn detector believes the user is done with their turn
        min_endpointing_delay=0.3,
        # maximum delay for endpointing, used when turn detector does not believe the user is done with their turn
        max_endpointing_delay=3.0,
        # enable background voice & noise cancellation, powered by Krisp
        # included at no additional cost with LiveKit Cloud
        # noise_cancellation=noise_cancellation.BVC(),
        chat_ctx=initial_ctx,
    )

    usage_collector = metrics.UsageCollector()

    @agent.on("metrics_collected")
    def on_metrics_collected(agent_metrics: metrics.AgentMetrics):
        metrics.log_metrics(agent_metrics)
        usage_collector.collect(agent_metrics)

    agent.start(ctx.room, participant)

    # The agent should be polite and greet the user when it joins :)
    await agent.say("सलाम! मैं आपका वॉयस असिस्टेंट हूँ... बताइए, मैं आपकी कैसे मदद कर सकता हूँ?", allow_interruptions=True)


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        ),
    )