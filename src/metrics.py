import jiwer
from sentence_transformers import SentenceTransformer, util

class MetricsEvaluator:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """
        Initializes the sentence transformer model.
        'all-MiniLM-L6-v2' is a lightweight, highly efficient model 
        that converts text into mathematical vectors .
        """
        print(f"Loading Semantic Similarity model ({model_name})...")
        self.embedder = SentenceTransformer(model_name)

    def calculate_wer(self, ground_truth: str, generated_text: str) -> float:
        """
        Calculates the Word Error Rate (WER).
        Score range: 0.0 (Perfect) to 1.0+ (Terrible).
        """
        # Standardize the text by making it lowercase and removing extra spaces
        truth = ground_truth.lower().strip()
        generated = generated_text.lower().strip()
        
        # Safety check: prevent division by zero if the string is empty
        if not truth:
            return 0.0 if not generated else 1.0
            
        # Calculate and return the score
        score = jiwer.wer(truth, generated)
        return round(score, 4)

    def calculate_similarity(self, ground_truth: str, generated_text: str) -> float:
        """
        Calculates semantic similarity using cosine distance.
        Score range: 0.0 (Completely unrelated) to 1.0 (Identical meaning).
        """
        # 1. Convert both sentences into high-dimensional vectors  
        embeddings1 = self.embedder.encode(ground_truth, convert_to_tensor=True)
        embeddings2 = self.embedder.encode(generated_text, convert_to_tensor=True)
        
        # 2. Calculate the cosine similarity  
        cosine_scores = util.cos_sim(embeddings1, embeddings2)
        
        # 3. Extract the actual number from the PyTorch tensor
        return round(cosine_scores.item(), 4)

# --- Quick Test ---
if __name__ == "__main__": 
    metrics = MetricsEvaluator()
    
    reference = "The capital of France is Paris."
    exact_match = "The capital of France is Paris."
    same_meaning = "Paris is the capital city of France."
    completely_wrong = "I like eating chocolate cake."
    
    print("\n--- Testing Word Error Rate (Lower is better) ---")
    print(f"Exact Match WER: {metrics.calculate_wer(reference, exact_match)}")
    print(f"Same Meaning WER: {metrics.calculate_wer(reference, same_meaning)}")
    
    print("\n--- Testing Semantic Similarity (Higher is better) ---")
    print(f"Exact Match Sim: {metrics.calculate_similarity(reference, exact_match)}")
    print(f"Same Meaning Sim: {metrics.calculate_similarity(reference, same_meaning)}")
    print(f"Completely Wrong Sim: {metrics.calculate_similarity(reference, completely_wrong)}")