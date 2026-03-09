import json
import os
from transcriber import AudioTranscriber
from metrics import MetricsEvaluator
from llm_judge import LLMJudge

def run_evaluation(dataset_path: str, output_path: str):
    """
    Runs the full Voice AI evaluation pipeline.
    """
    print("--- Initializing Evaluation Pipeline ---")
    
    # 1. Load the dataset
    if not os.path.exists(dataset_path):
        print(f"Error: Could not find {dataset_path}")
        return
        
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)

    # 2. Initialize our modular components
    transcriber = AudioTranscriber()
    metrics = MetricsEvaluator()
    judge = LLMJudge()
    
    results = []

    print(f"\nFound {len(dataset)} items to evaluate. Starting...\n")

    for item in dataset:
        audio_path = item["audio_path"]
        ground_truth = item["ground_truth"]
        item_id = item["id"]
        
        print(f"Evaluating {item_id}...")

        if not os.path.exists(audio_path):
            print(f"  -> Skipping: Audio file {audio_path} not found.")
            continue
            
        transcription_result = transcriber.transcribe(audio_path)
        generated_text = transcription_result["text"]
        latency = transcription_result["latency_seconds"]
         
        wer_score = metrics.calculate_wer(ground_truth, generated_text)
        sim_score = metrics.calculate_similarity(ground_truth, generated_text)
        
       
        hallucinated = judge.evaluate_hallucination(ground_truth, generated_text)
        
      
        evaluation_record = {
            "id": item_id,
            "ground_truth": ground_truth,
            "generated_text": generated_text,
            "metrics": {
                "latency_seconds": latency,
                "word_error_rate": wer_score,
                "semantic_similarity": sim_score,
                "hallucination_detected": hallucinated
            }
        }
        results.append(evaluation_record)
 
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\n--- Evaluation Complete! ---")
    print(f"Report saved to {output_path}")

if __name__ == "__main__": 
    DATASET_FILE = "../data/dataset.json"
    OUTPUT_REPORT = "../data/evaluation_report.json"
     
    run_evaluation(DATASET_FILE, OUTPUT_REPORT)