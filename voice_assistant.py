import os
import tempfile
from collections import deque

import anthropic
import numpy as np
import pygame                       # plays the spoken mp3
import sounddevice as sd            # records from the microphone
import speech_recognition as sr     # speech -> text
from dotenv import load_dotenv
from gtts import gTTS               # text -> speech (supports Kannada, needs internet)

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

MODEL = "claude-haiku-5-5"   # fast replies matter for voice
SAMPLE_RATE = 16000          # 16,000 sound samples per second

LANGUAGES = {
    "1": {
        "name": "Kannada",
        "stt": "kn-IN",
        "tts": "kn",
        "exit_words": ["ಬೈ", "ನಿಲ್ಲಿಸು", "ನಿಲ್ಲಿಸಿ", "ಸಾಕು", "bye", "stop", "exit"],
        "greeting": "ನಮಸ್ಕಾರ! ನಾನು ಜಾರ್ವಿಸ್. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?",
        "farewell": "ಧನ್ಯವಾದಗಳು! ನಿಮ್ಮ ಓದಿಗೆ ಶುಭವಾಗಲಿ.",
        "refusal": "ಕ್ಷಮಿಸಿ, ಇದರಲ್ಲಿ ನನಗೆ ಸಹಾಯ ಮಾಡಲು ಸಾಧ್ಯವಿಲ್ಲ.",
        "speech_error": "ಕ್ಷಮಿಸಿ, ನನಗೆ ಸ್ಪೀಚ್ ಸೇವೆಗೆ ಸಂಪರ್ಕ ಸಿಗುತ್ತಿಲ್ಲ. ದಯವಿಟ್ಟು ಇಂಟರ್ನೆಟ್ ಪರಿಶೀಲಿಸಿ.",
        "not_understood": "ಕ್ಷಮಿಸಿ, ನನಗೆ ಅರ್ಥವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.",
        "assistant_error": "ಕ್ಷಮಿಸಿ, ಸಹಾಯಕ ಸೇವೆಗೆ ಸಂಪರ್ಕ ಸಿಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಪ್ರಯತ್ನಿಸಿ.",
    },
    "2": {
        "name": "English",
        "stt": "en-US",
        "tts": "en",
        "exit_words": ["bye", "stop", "exit", "quit"],
        "greeting": "Hello! I'm Jarvis. How can I help you?",
        "farewell": "Thank you! Good luck with your studies.",
        "refusal": "I'm sorry, but I can't help with that request.",
        "speech_error": "Sorry, I can't reach the speech service. Please check your internet connection.",
        "not_understood": "Sorry, I didn't understand. Please say that again.",
        "assistant_error": "Sorry, I couldn't connect to the assistant service. Please try again.",
    },
    "3": {
        "name": "Hindi",
        "stt": "hi-IN",
        "tts": "hi",
        "exit_words": ["बाय", "रुको", "रुकिए", "बंद करो", "अलविदा", "bye", "stop", "exit"],
        "greeting": "नमस्ते! मैं जार्विस हूँ। मैं आपकी कैसे मदद कर सकता हूँ?",
        "farewell": "धन्यवाद! आपकी पढ़ाई के लिए शुभकामनाएँ।",
        "refusal": "क्षमा करें, मैं इस अनुरोध में मदद नहीं कर सकता।",
        "speech_error": "क्षमा करें, मैं वाणी सेवा से संपर्क नहीं कर पा रहा हूँ। कृपया अपना इंटरनेट जाँचें।",
        "not_understood": "क्षमा करें, मैं समझ नहीं पाया। कृपया फिर से बोलें।",
        "assistant_error": "क्षमा करें, मैं सहायक सेवा से जुड़ नहीं पाया। कृपया फिर कोशिश करें।",
    },
}

# Hands-free listening settings
BLOCK_SECONDS = 0.1          # check the mic every 0.1 second
WAIT_FOR_SPEECH = 8          # give up waiting after 8 seconds of silence
SILENCE_TO_STOP = 1.3        # stop recording after 1.3 seconds of silence
MAX_RECORD_SECONDS = 15      # never record longer than this

client = anthropic.Anthropic()
recognizer = sr.Recognizer()
pygame.mixer.init()

def choose_language():
    print("Choose your conversation language:")
    for number, language in LANGUAGES.items():
        print(f"{number}. {language['name']}")

    while True:
        choice = input("Enter 1, 2, or 3: ").strip()
        if choice in LANGUAGES:
            return LANGUAGES[choice]
        print("Invalid choice. Please enter 1, 2, or 3.")


# ---------- EARS: microphone -> Kannada text (no Enter key needed) ----------
def _level(block):
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))


def record_until_silence():
    """Waits for you to start talking, records, and stops when you go quiet."""
    chunk = int(BLOCK_SECONDS * SAMPLE_RATE)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        blocksize=chunk) as stream:
        # Measure the room noise for half a second to set the "talking" level
        noise = [_level(stream.read(chunk)[0]) for _ in range(5)]
        threshold = max(max(noise) * 2.5, 300)

        pre_roll = deque(maxlen=3)   # keeps the start of your first word
        frames, started = [], False
        waited, quiet = 0, 0

        while True:
            block, _ = stream.read(chunk)
            loud = _level(block) > threshold

            if not started:
                pre_roll.append(block)
                waited += 1
                if loud:
                    started = True
                    frames.extend(pre_roll)
                elif waited * BLOCK_SECONDS > WAIT_FOR_SPEECH:
                    return None      # nobody spoke
            else:
                frames.append(block)
                quiet = 0 if loud else quiet + 1
                if quiet * BLOCK_SECONDS >= SILENCE_TO_STOP:
                    break
                if len(frames) * BLOCK_SECONDS >= MAX_RECORD_SECONDS:
                    break

    return np.concatenate(frames)


def listen(language):
    print(f"\n🎤 Listening in {language['name']}...")
    audio = record_until_silence()
    if audio is None:
        return ""                    # silence: just listen again

    # Wrap the raw sound in the format SpeechRecognition understands
    audio_data = sr.AudioData(audio.tobytes(), SAMPLE_RATE, 2)
    try:
        # Free Google speech service: the audio is sent to Google to turn into text
        return recognizer.recognize_google(audio_data, language=language["stt"])
    except sr.UnknownValueError:
        return None  # could not understand


# ---------- BRAIN: text -> answer ----------
def think(conversation, language):
    system_prompt = (
        "You are Jarvis, a friendly voice assistant for engineering students. "
        f"The user chose {language['name']} for this conversation. "
        f"Understand the user and ALWAYS reply in simple, natural {language['name']}, "
        "using its usual writing system, like talking to a friend. "
        "Technical words may stay in English. "
        "Your answer will be read aloud, so reply in 1-3 short sentences, "
        "with no bullet points, markdown, emojis, or code. "
        "If it helps the conversation, end with a short question in the chosen language."
    )
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=system_prompt,
        messages=conversation,
        output_config={"effort": "low"},
    )
    if response.stop_reason == "refusal":
        return language["refusal"]
    return "".join(block.text for block in response.content if block.type == "text")


# ---------- MOUTH: Kannada text -> speech ----------
def speak(text, language):
    print(f"🤖 Jarvis: {text}")
    path = None
    try:
        # pyttsx3 needs a Kannada voice installed on the PC, so we use gTTS instead
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            path = f.name
        gTTS(text=text, lang=language["tts"]).save(path)

        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)
        pygame.mixer.music.unload()  # release the file so it can be deleted
    except Exception as error:
        print(f"   (Could not speak aloud: {error})")
    finally:
        if path and os.path.exists(path):
            os.remove(path)


def main():
    print("=== Voice Assistant (Jarvis) ===")
    print("Press Ctrl+C to quit anytime.")
    language = choose_language()
    print(f"Conversation language: {language['name']}")
    conversation = []  # memory, so you can ask follow-up questions
    speak(language["greeting"], language)

    while True:
        try:
            text = listen(language)
        except sr.RequestError:
            speak(language["speech_error"], language)
            continue
        except sd.PortAudioError:
            print("No microphone found. Plug one in and try again.")
            break

        if text == "":
            continue                 # silence, keep listening
        if text is None:
            speak(language["not_understood"], language)
            continue
        print(f"🧑 You said: {text}")

        if any(word in text.lower() for word in language["exit_words"]):
            speak(language["farewell"], language)
            break

        conversation.append({"role": "user", "content": text})
        try:
            reply = think(conversation, language)
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            break
        except (anthropic.APIStatusError, anthropic.APIConnectionError):
            conversation.pop()  # forget the question that failed
            speak(language["assistant_error"], language)
            continue

        conversation.append({"role": "assistant", "content": reply})
        speak(reply, language)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBye!")
