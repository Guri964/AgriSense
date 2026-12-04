import os
import logging
from datetime import datetime
from typing import Dict, Any

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, 
    HRFlowable, ListFlowable, ListItem, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

logger = logging.getLogger(__name__)

# Constants
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "generated_pdfs")
os.makedirs(PDF_OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------------

def sanitize_currency(text: Any) -> str:
    """
    Replaces the Indian Rupee symbol with 'Rs.' to prevent ReportLab 
    black-square rendering issues. Converts to string safely.
    """
    if text is None:
        return "N/A"
    # Ensure it's a string and replace all instances
    sanitized = str(text).replace("₹", "Rs. ")
    return sanitized

def create_header_footer(canvas, doc):
    """Canvas callback to draw the AgriSense branding header and page footers."""
    canvas.saveState()
    
    # Header Banner
    canvas.setFillColor(colors.HexColor('#16a34a')) # AgriSense Green
    canvas.rect(0, letter[1] - 40, letter[0], 40, fill=1, stroke=0)
    
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(40, letter[1] - 26, "AgriSense AI - Diagnostic and Advisory Report")
    
    # Footer
    canvas.setFillColor(colors.HexColor('#6b7280'))
    canvas.setFont("Helvetica", 9)
    canvas.drawString(40, 20, f"Page {doc.page}")
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    canvas.drawRightString(letter[0] - 40, 20, f"Generated on: {timestamp} | AgriSense Platform")
    
    # Top border line for footer
    canvas.setStrokeColor(colors.HexColor('#e5e7eb'))
    canvas.setLineWidth(1)
    canvas.line(40, 35, letter[0] - 40, 35)
    
    canvas.restoreState()

# -------------------------------------------------------------------------
# Main Generator
# -------------------------------------------------------------------------

def generate_report(session_id: str, final_plan: Dict[str, Any]) -> Dict[str, str]:
    """
    Generates a highly professional PDF report using ReportLab Platypus.
    Returns a dictionary containing the local file path and the download URL.
    """
    file_name = f"agrisense_report_{session_id}.pdf"
    file_path = os.path.join(PDF_OUTPUT_DIR, file_name)
    
    try:
        # Increase top margin to prevent overlapping with canvas banner
        doc = SimpleDocTemplate(file_path, pagesize=letter,
                                rightMargin=40, leftMargin=40,
                                topMargin=60, bottomMargin=50)
        
        styles = getSampleStyleSheet()
        
        # Professional Custom Styles
        section_title_style = ParagraphStyle(
            'SectionTitle', parent=styles['Heading2'], 
            fontSize=14, spaceBefore=10, spaceAfter=8, 
            textColor=colors.HexColor('#1f2937'), fontName='Helvetica-Bold'
        )
        normal_style = ParagraphStyle(
            'CustomNormal', parent=styles['Normal'], 
            fontSize=10, leading=14, textColor=colors.HexColor('#374151')
        )
        italic_style = ParagraphStyle(
            'CustomItalic', parent=normal_style, fontName='Helvetica-Oblique'
        )
        clinical_style = ParagraphStyle(
            'Clinical', parent=normal_style,
            leftIndent=10, rightIndent=10, fontSize=10.5, leading=15, 
            backColor=colors.HexColor('#f8fafc'), borderPadding=10, 
            borderColor=colors.HexColor('#cbd5e1'), borderWidth=1
        )
        
        elements = []

        # Extract Raw Data
        raw_outputs = final_plan.get("raw_agent_outputs", {})
        detection_data = raw_outputs.get("detection", {})
        market_data = raw_outputs.get("market", {})
        
        # Apply currency sanitization to raw strings immediately
        mandi_price = sanitize_currency(market_data.get("mandi_price_current", "N/A"))
        treatment_cost = sanitize_currency(market_data.get("treatment_cost_per_acre", "N/A"))
        roi = sanitize_currency(final_plan.get('roi_multiplier', 'N/A'))
        econ_decision = sanitize_currency(final_plan.get('economic_decision', 'N/A'))
        climate_adv = sanitize_currency(final_plan.get('climate_advisory', 'N/A'))
        clinical_para = sanitize_currency(final_plan.get("clinical_advisory_paragraph", "Standard monitoring recommended."))

        # --- 1. Report Metadata & Session Info (Card Style) ---
        elements.append(Paragraph("System Metadata and Session Details", section_title_style))
        
        agent_latencies = final_plan.get("agent_latencies", {})
        latency_str = f"Total: {final_plan.get('total_latency_ms', 0)} ms " \
                      f"(CNN: {agent_latencies.get('pest_agent', 0)} ms | " \
                      f"RAG: {agent_latencies.get('rag_agent', 0)} ms | " \
                      f"WTH: {agent_latencies.get('weather_agent', 0)} ms | " \
                      f"MKT: {agent_latencies.get('market_agent', 0)} ms)"

        # Crop with provenance suffix (approved AI-detected crop workflow)
        crop_value = final_plan.get("crop") or "Unknown"
        crop_source = final_plan.get("crop_source")
        crop_suffix = {
            "ai_detected": " (AI-detected)",
            "farmer_corrected": " (farmer-corrected)",
            "farmer_provided": " (farmer-provided)",
        }.get(crop_source, "")

        meta_data = [
            ["Session ID:", Paragraph(str(session_id), normal_style), "Crop:", Paragraph(sanitize_currency(f"{crop_value}{crop_suffix}"), normal_style)],
            ["Location:", Paragraph(sanitize_currency(final_plan.get("location", "Unknown")), normal_style), "Processing:", Paragraph(latency_str, normal_style)]
        ]
        
        t_meta = Table(meta_data, colWidths=[1.0*inch, 2.1*inch, 0.8*inch, 3.3*inch])
        t_meta.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f9fafb')),
            ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#374151')),
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('INNERGRID', (0,0), (-1,-1), 0.25, colors.HexColor('#e5e7eb')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#d1d5db')),
            ('PADDING', (0,0), (-1,-1), 8),
        ]))
        elements.append(t_meta)
        elements.append(Spacer(1, 0.2 * inch))

        # --- 2. Disease Detection & Risk Badge ---
        risk_level = str(final_plan.get("overall_risk_level", "Unknown"))
        risk_color_map = {
            "Critical": colors.HexColor('#dc2626'), 
            "High": colors.HexColor('#ea580c'),     
            "Moderate": colors.HexColor('#eab308'), 
            "Low": colors.HexColor('#22c55e')       
        }
        bg_color = risk_color_map.get(risk_level, colors.HexColor('#6b7280'))
        
        # Create a professional badge by using a colored table cell
        badge = Paragraph(f"<font color='white'><b>  {risk_level.upper()} RISK  </b></font>", normal_style)
        
        disease_data = [
            ["Detected Pathology:", Paragraph(sanitize_currency(final_plan.get("detected_disease", "Unknown")), normal_style)],
            ["AI Confidence Score:", Paragraph(f"{final_plan.get('confidence_score', 0.0) * 100:.1f} percent", normal_style)],
            ["Platform Assessment:", badge]
        ]
        
        t_disease = Table(disease_data, colWidths=[1.8*inch, 5.4*inch])
        t_disease.setStyle(TableStyle([
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('TEXTCOLOR', (0,0), (0,-1), colors.HexColor('#1f2937')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
            # Style the badge cell specifically
            ('BACKGROUND', (1,2), (1,2), bg_color),
            ('ALIGN', (1,2), (1,2), 'CENTER'),
        ]))
        
        det_section = KeepTogether([
            Paragraph("Pathology and Risk Assessment", section_title_style),
            t_disease
        ])
        elements.append(det_section)
        elements.append(Spacer(1, 0.2 * inch))

        # --- 3. Image Analysis (Side-by-Side if available) ---
        original_img_path = final_plan.get("image_path")
        heatmap_path = detection_data.get("heatmap_path")
        
        img_table_data = []
        img_captions = []
        
        def process_image(path, target_width):
            try:
                if path and os.path.exists(path):
                    img = Image(path)
                    img.drawWidth = target_width
                    img.drawHeight = (img.drawWidth / img.imageWidth) * img.imageHeight
                    return img
            except Exception as e:
                logger.error(f"Image load error for {path}: {str(e)}")
            return None

        # Determine layout based on available images
        if original_img_path and os.path.exists(original_img_path) and heatmap_path and os.path.exists(heatmap_path):
            img1 = process_image(original_img_path, 3.5 * inch)
            img2 = process_image(heatmap_path, 3.5 * inch)
            if img1 and img2:
                img_table_data.append([img1, img2])
                img_captions.append([
                    Paragraph("<i>Original Uploaded Scan</i>", italic_style),
                    Paragraph("<i>AI GradCAM Heatmap</i>", italic_style)
                ])
        elif heatmap_path and os.path.exists(heatmap_path):
            img = process_image(heatmap_path, 4.5 * inch)
            if img:
                img_table_data.append([img])
                img_captions.append([Paragraph("<i>AI GradCAM Heatmap</i>", italic_style)])

        if img_table_data:
            img_section = [Paragraph("Visual Diagnostics", section_title_style)]
            
            t_imgs = Table(img_table_data)
            t_imgs.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE')]))
            img_section.append(t_imgs)
            
            t_caps = Table(img_captions)
            t_caps.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER'), ('TOPPADDING', (0,0), (-1,-1), 2)]))
            img_section.append(t_caps)
            
            elements.append(KeepTogether(img_section))
            elements.append(Spacer(1, 0.2 * inch))

        # --- 4. Environmental & Economic Analysis (Report Card) ---
        # Wrapping in KeepTogether to prevent splitting
        env_econ_section = []
        env_econ_section.append(Paragraph("Environmental and Economic Analysis", section_title_style))
        
        # Wrapping text in Paragraphs forces text wrap and prevents table bleeding
        env_econ_data = [
            ["Meteorological Risk Factors", "", "Market and Financial Analysis", ""],
            ["Weather Risk Score:", Paragraph(f"{final_plan.get('weather_risk_score', 'N/A')} out of 10", normal_style), "Current Mandi Price:", Paragraph(mandi_price, normal_style)],
            ["Risk Modifier:", Paragraph(sanitize_currency(final_plan.get('weather_modifier', 'N/A')), normal_style), "Treatment Est.:", Paragraph(treatment_cost, normal_style)],
            ["Climate Advisory:", Paragraph(climate_adv, normal_style), "ROI Multiplier:", Paragraph(f"{roi}x", normal_style)],
            ["", "", "Economic Decision:", Paragraph(econ_decision, normal_style)]
        ]
        
        t_env_econ = Table(env_econ_data, colWidths=[1.4*inch, 2.2*inch, 1.4*inch, 2.2*inch])
        t_env_econ.setStyle(TableStyle([
            # Header Row Style
            ('SPAN', (0,0), (1,0)),
            ('SPAN', (2,0), (3,0)),
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e5e7eb')),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('TEXTCOLOR', (0,0), (-1,0), colors.HexColor('#1f2937')),
            ('ALIGN', (0,0), (-1,0), 'CENTER'),
            
            # Data Styles
            ('FONTNAME', (0,1), (0,-1), 'Helvetica-Bold'), # Left col bold labels
            ('FONTNAME', (2,1), (2,-1), 'Helvetica-Bold'), # Right col bold labels
            ('ALIGN', (0,1), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            
            # Grid and Box
            ('INNERGRID', (0,1), (-1,-1), 0.25, colors.HexColor('#d1d5db')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#9ca3af')),
            ('PADDING', (0,0), (-1,-1), 8),
        ]))
        env_econ_section.append(t_env_econ)
        elements.append(KeepTogether(env_econ_section))
        elements.append(Spacer(1, 0.2 * inch))

        # --- 5. Clinical Advisory Paragraph ---
        elements.append(Paragraph("Clinical Agronomic Summary", section_title_style))
        elements.append(Paragraph(clinical_para, clinical_style))
        elements.append(Spacer(1, 0.2 * inch))

        # --- 6. Agent Action Plan ---
        action_section = []
        action_section.append(Paragraph("5-Point Farmer Action Plan", section_title_style))
        
        action_plan_raw = final_plan.get("final_farmer_action_plan", [])
        list_items = []
        for point in action_plan_raw:
            clean_point = sanitize_currency(point)
            list_items.append(ListItem(Paragraph(clean_point, normal_style)))
        
        if list_items:
            # Add a nice left border to the list
            list_block = ListFlowable(list_items, bulletType='bullet', start='square', bulletColor=colors.HexColor('#16a34a'))
            action_section.append(list_block)
        else:
            action_section.append(Paragraph("No structured action plan generated.", normal_style))
            
        elements.append(KeepTogether(action_section))
        elements.append(Spacer(1, 0.3 * inch))

        # --- 7. Disclaimer ---
        disclaimer_text = (
            "<b>Disclaimer:</b> This document is generated by the AgriSense Artificial Intelligence Platform. "
            "The environmental, economic, and pathological assessments provided are intended for advisory purposes only. "
            "Please consult with a certified local agricultural extension officer, state agronomist, or domain expert "
            "before applying any chemical treatments or altering field management practices based on this automated report."
        )
        elements.append(KeepTogether([
            HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cbd5e1')),
            Spacer(1, 0.1 * inch),
            Paragraph(disclaimer_text, ParagraphStyle('Disclaimer', parent=styles['Normal'], fontSize=8, leading=11, textColor=colors.gray))
        ]))

        # --- Build PDF ---
        doc.build(elements, onFirstPage=create_header_footer, onLaterPages=create_header_footer)
        logger.info(f"Successfully generated high-fidelity PDF report: {file_path}")
        
        return {
            "pdf_path": file_path,
            "download_url": f"/report/download/{session_id}"
        }

    except Exception as e:
        logger.error(f"Failed to generate PDF report: {str(e)}")
        return {
            "pdf_path": None,
            "download_url": None,
            "error": str(e)
        }