import csv
import os
from collections import defaultdict
from evaluator import build_confusion_matrix, save_confusion_matrix_csv, save_summary_csv, ALLOWED_INTENTS, MODEL_PROVIDER, SARVAM_MODEL_ID
from metrics_engine import compute_accuracy, compute_false_positive_rate, compute_latency_percentiles, compute_precision_recall_f1

def generate_reports():
    input_file = r"p:\agent\Orchestrator_Agent\combined\benchmark_detailed_results_partial.csv"
    output_dir = r"p:\agent\Orchestrator_Agent\combined"
    
    if not os.path.exists(input_file):
        print("No partial results found yet.")
        return
        
    actuals = []
    predictions = []
    latencies = []
    input_tokens_all = []
    output_tokens_all = []
    json_valid_true = 0
    schema_compliant_true = 0
    failure_count = 0
    retry_count = 0
    language_tracker = {}
    
    total_cost = 0.0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            actual = row["actual_label"]
            pred = row["predicted_label"]
            actuals.append(actual)
            predictions.append(pred)
            
            lat = float(row["latency_seconds"])
            latencies.append(lat)
            
            in_tok = int(row["input_tokens"])
            out_tok = int(row["output_tokens"])
            input_tokens_all.append(in_tok)
            output_tokens_all.append(out_tok)
            
            if row["json_validity"].lower() == "true":
                json_valid_true += 1
            if row["schema_compliance"].lower() == "true":
                schema_compliant_true += 1
                
            failure_count += int(row["failure_count"])
            retry_count += int(row["retry_count"])
            total_cost += float(row["request_cost"])
            
            lang = row["language"]
            if lang not in language_tracker:
                language_tracker[lang] = {"total": 0, "correct": 0}
            language_tracker[lang]["total"] += 1
            if actual == pred:
                language_tracker[lang]["correct"] += 1

    total_requests = len(actuals)
    if total_requests == 0:
        return

    confusion_matrix = build_confusion_matrix(list(zip(actuals, predictions)))
    latency_metrics = {k: f"{v:.6f}" for k, v in compute_latency_percentiles(latencies).items()}
    overall_accuracy = compute_accuracy(predictions, actuals)
    cls_metrics = compute_precision_recall_f1(confusion_matrix)
    guardrail_fpr = compute_false_positive_rate(actuals, predictions, out_of_scope_label="out_of_scope")

    total_input_tokens = sum(input_tokens_all)
    total_output_tokens = sum(output_tokens_all)
    avg_input_tokens = (total_input_tokens / total_requests) if total_requests else 0.0
    avg_output_tokens = (total_output_tokens / total_requests) if total_requests else 0.0

    avg_cost_per_request = (total_cost / total_requests) if total_requests else 0.0
    cost_per_1k_queries = avg_cost_per_request * 1000.0

    multilingual_accuracy = {}
    for language, counts in language_tracker.items():
        total = counts["total"]
        acc = (counts["correct"] / total) if total else 0.0
        multilingual_accuracy[language] = {
            "total": total,
            "correct": counts["correct"],
            "accuracy": round(acc, 6),
        }

    report = {
        "model_config": {
            "model_provider": MODEL_PROVIDER,
            "model_id": SARVAM_MODEL_ID,
            "dataset": "partial_run",
            "total_requests": total_requests,
            "allowed_intents": list(ALLOWED_INTENTS),
        },
        "latency_seconds": latency_metrics,
        "token_usage": {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_input_tokens": round(avg_input_tokens, 6),
            "avg_output_tokens": round(avg_output_tokens, 6),
        },
        "classification": {
            "overall_accuracy": overall_accuracy,
            "per_intent": cls_metrics,
        },
        "guardrail": {
            "false_positive_rate": guardrail_fpr,
        },
        "multilingual": multilingual_accuracy,
        "cost": {
            "total_cost": round(total_cost, 8),
            "avg_cost_per_request": round(avg_cost_per_request, 8),
            "cost_per_1k_queries": round(cost_per_1k_queries, 8),
        },
        "quality": {
            "json_validity_rate": round((json_valid_true / total_requests) if total_requests else 0.0, 6),
            "schema_compliance_rate": round((schema_compliant_true / total_requests) if total_requests else 0.0, 6),
            "failure_count": failure_count,
            "retry_count": retry_count,
        },
        "misclassification_matrix": confusion_matrix,
    }

    misclassification_csv = os.path.join(output_dir, "misclassification.csv")
    summary_csv = os.path.join(output_dir, "benchmark_summary.csv")

    save_confusion_matrix_csv(misclassification_csv, confusion_matrix)
    save_summary_csv(summary_csv, report)
    print(f"Generated partial reports for {total_requests} records.")

if __name__ == '__main__':
    generate_reports()
