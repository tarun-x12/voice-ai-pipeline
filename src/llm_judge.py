import ollama

class LLMJudge:
    def __init__(self, model_name="llama3.2"): 
        print(f"Initializing Local LLM Judge ({model_name})...")
        self.model_name = model_name

    def evaluate_hallucination(self, ground_truth: str, generated_text: str) -> int:
         
        prompt = f"""
        You are a strict, objective evaluation judge for a Voice AI system.
        Compare the 'Ground Truth' (what should have been said) with the 'Generated Text' (what the AI actually said).
        
        Ground Truth: "{ground_truth}"
        Generated Text: "{generated_text}"
        
        Did the Generated Text hallucinate, make up facts, or introduce factual errors not present in the Ground Truth?
        Respond ONLY with the number 1 (if there is a hallucination) or 0 (if it is factually consistent). Do not include any other words.
        """
        
        try: 
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    "temperature": 0.0,  # for randomness
                    "seed": 42,          # Forces exact same processing path every time
                    "top_p": 1.0
                }
            )
            
            result = response['message']['content'].strip()
             
            if "1" in result:
                return 1
            else:
                return 0
                
        except Exception as e:
            print(f"Error connecting to Ollama: {e}")
            print("Make sure the Ollama app is running in the background!")
            return 1 # Default to fail if the judge crashes
 
if __name__ == "__main__":
    judge = LLMJudge()
    
    truth = "The server went down due to a DNS configuration error."
    good_generation = "A DNS error caused the server to crash."
    hallucination = "The server went down due to a DNS error and hackers stole the data."
    
    print("\n--- Testing Hallucination Rate (0 = Good, 1 = Hallucinated) ---")
    print(f"Good Generation Score: {judge.evaluate_hallucination(truth, good_generation)}")
    print(f"Hallucination Score: {judge.evaluate_hallucination(truth, hallucination)}")