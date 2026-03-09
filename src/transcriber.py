import time
from faster_whisper import WhisperModel

class AudioTranscriber:
    def __init__(self, model_size="base"):
        """
        Initializes the Faster-Whisper model. 
        'base' is a good balance of speed and accuracy for testing.
        compute_type="int8" quantizes the model to run faster and use less RAM.
        """
        print(f"Loading Whisper model ({model_size})...")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        
    def transcribe(self, audio_path: str) -> dict:
        """
        Transcribes audio and calculates processing latency.
        Returns a dictionary with the text and the time taken.
        """
        start_time = time.time()
        
        # Transcribe the audio
        segments, info = self.model.transcribe(audio_path, beam_size=5)
        
        # Faster-whisper returns a generator, so we must iterate through segments
        transcription = ""
        for segment in segments:
            transcription += segment.text + " "
            
        end_time = time.time()
        latency = end_time - start_time
        
        return {
            "text": transcription.strip(),
            "latency_seconds": round(latency, 4)
        }

if __name__ == "__main__":
    
    transcriber = AudioTranscriber()