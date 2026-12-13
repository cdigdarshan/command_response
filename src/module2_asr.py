import speech_recognition as sr

def transcribe_audio(file_source):
    r = sr.Recognizer()
    try:
        with sr.AudioFile(file_source) as source:
            audio_data = r.record(source)
        return r.recognize_google(audio_data)
    except sr.UnknownValueError:
        return "Error: Speech could not be understood"
    except sr.RequestError as e:
        return f"Error: Could not request results; {e}"
    except Exception as e:
        return f"Error: {e}"
