import argparse
import json
import csv
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def generate_report(input_dir, output_pdf):
    # Load JSON data
    report_json_path = os.path.join(input_dir, 'benchmark_report.json')
    if not os.path.exists(report_json_path):
        print(f"Error: {report_json_path} not found.")
        return

    with open(report_json_path, 'r') as f:
        data = json.load(f)
        
    doc = SimpleDocTemplate(output_pdf, pagesize=letter)
    elements = []
    
    styles = getSampleStyleSheet()
    title_style = styles['Title']
    heading_style = styles['Heading2']
    normal_style = styles['Normal']
    
    # Title
    elements.append(Paragraph("Orchestrator Agent Benchmark Report", title_style))
    elements.append(Paragraph("Logic Optimization Verification Run", normal_style))
    elements.append(Spacer(1, 24))
    
    # Meta info
    elements.append(Paragraph(f"<b>Model ID:</b> {data['model_config']['model_id']}", normal_style))
    elements.append(Paragraph(f"<b>Dataset:</b> {data['model_config']['dataset']}", normal_style))
    elements.append(Paragraph(f"<b>Overall Accuracy:</b> {data['classification']['overall_accuracy'] * 100:.1f}%", normal_style))
    elements.append(Spacer(1, 24))
    
    # Summary Metrics
    elements.append(Paragraph("1. Primary Performance Metrics", heading_style))
    summary_data = [
        ["Metric", "Value"],
        ["Overall Accuracy", f"{data['classification']['overall_accuracy'] * 100:.1f}%"],
        ["Latency (P50)", f"{data['latency_seconds']['p50']}s"],
        ["Latency (P90)", f"{data['latency_seconds']['p90']}s"],
        ["Latency (P99)", f"{data['latency_seconds']['p99']}s"],
        ["JSON Validity Rate", f"{data['quality']['json_validity_rate'] * 100:.1f}%"],
        ["Schema Compliance", f"{data['quality']['schema_compliance_rate'] * 100:.1f}%"],
        ["Guardrail FPR", f"{data['guardrail']['false_positive_rate']:.4f}"]
    ]
    t = Table(summary_data, colWidths=[200, 200])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkgrey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    elements.append(t)
    elements.append(Spacer(1, 24))
    
    # Multilingual Breakdown
    elements.append(Paragraph("2. Multilingual Performance Breakdown", heading_style))
    multi_data = [["Language", "Total Queries", "Correct", "Accuracy"]]
    # Sort for consistent display
    langs = sorted(data['multilingual'].keys())
    for lang in langs:
        m = data['multilingual'][lang]
        multi_data.append([lang.capitalize(), str(m['total']), str(m['correct']), f"{m['accuracy'] * 100:.1f}%"])
    
    t_multi = Table(multi_data, colWidths=[100, 100, 100, 100])
    t_multi.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey])
    ]))
    elements.append(t_multi)
    elements.append(Spacer(1, 24))
    
    # Confusion Matrix
    elements.append(Paragraph("3. Intent Confusion Matrix (Actual vs Predicted)", heading_style))
    intents = data['model_config']['allowed_intents']
    matrix_head = ["Actual \\ Pred"] + [i.replace('_', '\n') for i in intents]
    matrix_data = [matrix_head]
    for actual in intents:
        row = [actual.replace('_', ' ')]
        for pred in intents:
            val = data['misclassification_matrix'].get(actual, {}).get(pred, 0)
            row.append(str(val))
        matrix_data.append(row)
        
    t_matrix = Table(matrix_data, colWidths=[90, 75, 75, 75, 75, 75])
    t_matrix.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')
    ]))
    elements.append(t_matrix)
    elements.append(Spacer(1, 24))
    
    # Token Usage
    elements.append(Paragraph("4. Token and Cost Analysis", heading_style))
    token_usage = [
        ["Dimension", "Average", "Total"],
        ["Input Tokens", f"{data['token_usage']['avg_input_tokens']:.1f}", f"{data['token_usage']['total_input_tokens']}"],
        ["Output Tokens", f"{data['token_usage']['avg_output_tokens']:.1f}", f"{data['token_usage']['total_output_tokens']}"],
        ["Total Cost", "-", f"${data['cost']['total_cost']:.4f}"]
    ]
    t_tokens = Table(token_usage, colWidths=[150, 125, 125])
    t_tokens.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkred),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    elements.append(t_tokens)

    # Note about the detail results
    elements.append(Spacer(1, 30))
    elements.append(Paragraph(f"<i>Note: This PDF summarizes the performance of queries from {data['model_config'].get('dataset', 'benchmark')}. Full detailed logs can be found in the benchmark_detailed_results.csv file.</i>", normal_style))
    
    doc.build(elements)
    print(f"Report successfully generated at: {os.path.abspath(output_pdf)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PDF report from benchmark outputs")
    parser.add_argument("--input-dir", default="benchmark_outputs", help="Directory containing benchmark_report.json")
    parser.add_argument("--output-file", default=None, help="Path for the output PDF (default: input_dir/Orchestrator_Benchmark_Report.pdf)")
    args = parser.parse_args()
    
    output_pdf = args.output_file if args.output_file else os.path.join(args.input_dir, 'Orchestrator_Benchmark_Report.pdf')
    generate_report(args.input_dir, output_pdf)
