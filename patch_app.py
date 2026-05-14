#!/usr/bin/env python3
import re
import shutil
from datetime import datetime

def create_backup(filepath):
    """Create a backup of the original file"""
    backup_path = f"{filepath}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(filepath, backup_path)
    print(f"✓ Backup created: {backup_path}")
    return backup_path

def find_function_bounds(content, func_name):
    """Find the start and end of a function definition"""
    pattern = rf'^def {func_name}\([^)]*\):'
    lines = content.split('\n')
    
    start_line = None
    for i, line in enumerate(lines):
        if re.match(pattern, line):
            start_line = i
            break
    
    if start_line is None:
        return None, None
    
    # Find the end of the function (next def at same indentation level)
    base_indent = len(lines[start_line]) - len(lines[start_line].lstrip())
    end_line = None
    
    for i in range(start_line + 1, len(lines)):
        line = lines[i]
        if line.strip() == '':
            continue
        current_indent = len(line) - len(line.lstrip())
        
        # Check if we hit another function or class at same/lower indentation
        if current_indent <= base_indent and (line.strip().startswith('def ') or 
                                               line.strip().startswith('class ') or
                                               line.strip().startswith('@app.')):
            end_line = i
            break
    
    if end_line is None:
        end_line = len(lines)
    
    return start_line, end_line

# The FIXED create_pdf_report function
FIXED_CREATE_PDF_REPORT = '''def create_pdf_report(record, details, plot_path):
    """
    FULLY FIXED: Generate comprehensive PDF report with all analysis diagrams
    
    FIXES:
    1. Analysis Date shows actual timestamp instead of plot filename
    2. Duration extracted from details instead of showing N/A
    3. Plot path properly handled (was receiving JSON string)
    4. RMS Energy extracted from details
    """
    try:
        # Create temporary file for PDF
        pdf_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
        pdf_path = pdf_file.name
        pdf_file.close()
        
        doc = SimpleDocTemplate(
            pdf_path,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=60,
            bottomMargin=40
        )
        
        elements = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#34495e'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        )
        
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=10,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=6
        )
        
        # ==========================================
        # FIX 1: Proper record extraction
        # ==========================================
        record_id = record[0]
        user_id = record[1]
        filename = record[2]
        prediction = record[3]
        confidence = float(record[4]) if record[4] else 0.0
        details_json = record[5] if len(record) > 5 else None
        plot_filename = record[6] if len(record) > 6 else None  # This is the ACTUAL plot filename
        created_at = record[7] if len(record) > 7 else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # ==========================================
        # FIX 2: Handle plot_path parameter properly
        # ==========================================
        actual_plot_filename = plot_filename
        
        # If plot_path looks like JSON, ignore it and use plot_filename
        if isinstance(plot_path, str) and plot_path.startswith('{'):
            print(f"⚠ Warning: plot_path is JSON string, using plot_filename from record: {plot_filename}")
            actual_plot_filename = plot_filename
        elif plot_path:
            actual_plot_filename = plot_path
        
        print(f"Using plot filename: {actual_plot_filename}")
        
        # ==========================================
        # FIX 3: Extract audio features from details
        # ==========================================
        audio_features = details.get('audio_features', {}) if details else {}
        pred_details = details.get('prediction_details', {}) if details else {}
        
        # Extract actual values
        duration = audio_features.get('duration', 0)
        sample_rate = audio_features.get('sample_rate', 16000)
        rms_energy = audio_features.get('rms_energy', 0)
        spectral_centroid = audio_features.get('spectral_centroid')
        zero_crossing_rate = audio_features.get('zero_crossing_rate')
        
        print(f"Extracted audio features:")
        print(f"  Duration: {duration}")
        print(f"  RMS Energy: {rms_energy}")
        
        # Determine color
        if prediction == "FAKE" or prediction == "PARTIAL_SPOOF":
            pred_color = colors.HexColor('#dc3545')
        else:
            pred_color = colors.HexColor('#28a745')
        
        # Title
        title = Paragraph("🎵 SpectraGuard", title_style)
        elements.append(title)
        
        subtitle = Paragraph("Voice Authenticity Analysis Report", heading_style)
        elements.append(subtitle)
        elements.append(Spacer(1, 20))
        
        # ==========================================
        # FIX 4: Summary table with CORRECT date
        # ==========================================
        summary_data = [
            ['Classification:', prediction],
            ['Confidence:', f"{confidence:.1f}%"],
            ['File:', filename],
            ['Analysis Date:', created_at],  # ✅ Use created_at, NOT plot filename!
            ['Report ID:', f"#{record_id}"]
        ]
        
        summary_table = Table(summary_data, colWidths=[2*inch, 4*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8f9fa')),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#495057')),
            ('TEXTCOLOR', (1, 0), (1, 0), pred_color),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('PADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6'))
        ]))
        
        elements.append(summary_table)
        elements.append(Spacer(1, 30))
        
        # Detection Details
        elements.append(Paragraph("Detection Analysis", heading_style))
        
        detection_data = [
            ['Model:', pred_details.get('model_version', 'Conformer_ASVspoof2019_v1.0')],
            ['Detection Method:', pred_details.get('detection_method', 'Segment-wise Analysis')],
            ['Raw Score:', f"{pred_details.get('raw_score', 0):.4f}"],
            ['Detection Threshold:', f"{pred_details.get('detection_threshold', 0.35):.2f}"],
            ['Confirmation Threshold:', f"{pred_details.get('confirmation_threshold', 0.55):.2f}"],
        ]
        
        if pred_details.get('is_partial_spoof'):
            detection_data.append(['Spoof Type:', 'PARTIAL SPOOF DETECTED'])
        
        if pred_details.get('spoof_segments'):
            segments = pred_details['spoof_segments']
            detection_data.append(['Spoof Segments:', f"{len(segments)} segments detected"])
            total_duration = sum(seg.get('duration', 0) for seg in segments)
            detection_data.append(['Total Spoof Duration:', f"{total_duration:.2f}s"])
        
        detection_table = Table(detection_data, colWidths=[2.5*inch, 3.5*inch])
        detection_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#495057')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6'))
        ]))
        
        elements.append(detection_table)
        elements.append(Spacer(1, 20))
        
        # ==========================================
        # FIX 5: Audio Features with actual values
        # ==========================================
        elements.append(Paragraph("Audio Features", heading_style))
        
        features_data = [
            ['Duration:', f"{duration:.2f} seconds" if duration > 0 else "N/A"],
            ['Sample Rate:', f"{sample_rate} Hz"],
            ['Channels:', str(audio_features.get('channels', 1))],
            ['RMS Energy:', f"{rms_energy:.6f}" if rms_energy > 0 else "N/A"],
        ]
        
        if spectral_centroid and spectral_centroid > 0:
            features_data.append(['Spectral Centroid:', f"{spectral_centroid:.2f} Hz"])
        
        if zero_crossing_rate and zero_crossing_rate > 0:
            features_data.append(['Zero Crossing Rate:', f"{zero_crossing_rate:.6f}"])
        
        if audio_features.get('recording_source'):
            features_data.append(['Source:', audio_features['recording_source']])
        
        features_table = Table(features_data, colWidths=[2.5*inch, 3.5*inch])
        features_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#495057')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6'))
        ]))
        
        elements.append(features_table)
        elements.append(Spacer(1, 20))
        
        # Spoof Segments Table
        if pred_details.get('spoof_segments') and len(pred_details['spoof_segments']) > 0:
            elements.append(PageBreak())
            elements.append(Paragraph("Detected Spoof Segments", heading_style))
            elements.append(Spacer(1, 10))
            
            segments = pred_details['spoof_segments']
            seg_data = [['#', 'Start Time', 'End Time', 'Duration', 'Score', 'Confidence']]
            
            for idx, seg in enumerate(segments, 1):
                seg_data.append([
                    str(idx),
                    f"{seg.get('start', 0):.3f}s",
                    f"{seg.get('end', 0):.3f}s",
                    f"{seg.get('duration', 0):.3f}s",
                    f"{seg.get('score', 0):.4f}",
                    f"{seg.get('confidence', 0):.3f}"
                ])
            
            seg_table = Table(seg_data, colWidths=[0.4*inch, 1*inch, 1*inch, 1*inch, 1*inch, 1*inch])
            seg_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#343a40')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('BACKGROUND', (0, 1), (-1, -1), colors.white),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')])
            ]))
            
            elements.append(seg_table)
            elements.append(Spacer(1, 20))
        
        # ==========================================
        # FIX 6: Visualization with proper path
        # ==========================================
        elements.append(PageBreak())
        elements.append(Paragraph("Complete Analysis Visualization", heading_style))
        elements.append(Spacer(1, 10))
        
        plot_found = False
        
        if actual_plot_filename and not actual_plot_filename.startswith('{'):
            possible_paths = [
                os.path.join(app.config['PLOT_FOLDER'], actual_plot_filename),
                actual_plot_filename,
                os.path.join('static/plots', actual_plot_filename),
                os.path.join('static', 'plots', actual_plot_filename),
            ]
            
            for full_plot_path in possible_paths:
                if os.path.exists(full_plot_path):
                    try:
                        img = Image(full_plot_path, width=7*inch, height=5.5*inch)
                        elements.append(img)
                        elements.append(Spacer(1, 10))
                        
                        caption_text = """
                        <i>The visualization above includes: Waveform with spoof regions, Mel-Spectrogram, 
                        MFCC features, Continuous spoof probability timeline, Spectral features analysis, 
                        and classification probabilities.</i>
                        """
                        caption_style = ParagraphStyle('Caption', parent=normal_style, fontSize=8, 
                                                      textColor=colors.HexColor('#6c757d'), alignment=TA_CENTER)
                        elements.append(Paragraph(caption_text, caption_style))
                        plot_found = True
                        print(f"✓ Successfully loaded plot from: {full_plot_path}")
                        break
                    except Exception as e:
                        print(f"  Error loading: {e}")
                        continue
        
        if not plot_found:
            error_msg = f"Visualization not available for this analysis"
            elements.append(Paragraph(error_msg, normal_style))
            print(f"⚠ Plot not found. Attempted filename: {actual_plot_filename}")
        
        # Interpretation Guide
        elements.append(PageBreak())
        elements.append(Paragraph("Interpretation Guide", heading_style))
        elements.append(Spacer(1, 10))
        
        interpretation_text = """
        <b>Understanding Your Results:</b><br/><br/>
        
        <b>Classification Types:</b><br/>
        • <b>REAL:</b> Audio appears to be genuine human speech<br/>
        • <b>FAKE:</b> Significant spoofing detected throughout the audio<br/>
        • <b>PARTIAL_SPOOF:</b> Portions show signs of manipulation<br/><br/>
        
        <b>Confidence Score:</b><br/>
        Represents the model's certainty. Higher scores (>80%) indicate stronger confidence.<br/><br/>
        
        <b>Visual Analysis Components:</b><br/>
        • <b>Waveform:</b> Audio amplitude over time with highlighted spoof regions<br/>
        • <b>Mel-Spectrogram:</b> Frequency content visualization<br/>
        • <b>MFCC Features:</b> Acoustic features for synthesis detection<br/>
        • <b>Spoof Probability Timeline:</b> Continuous probability curve<br/>
        • <b>Spectral Features:</b> Spectral centroid and rolloff patterns<br/><br/>
        
        <b>Model Information:</b><br/>
        Conformer neural network trained on ASVspoof 2019 (3GB dataset) with 
        sliding window analysis for partial spoof detection.
        """
        
        elements.append(Paragraph(interpretation_text, normal_style))
        
        # Footer
        elements.append(Spacer(1, 30))
        
        footer_style = ParagraphStyle('Footer', parent=styles['Normal'], 
                                      fontSize=8, textColor=colors.HexColor('#6c757d'), 
                                      alignment=TA_CENTER)
        
        footer_text = f"""
        <br/><br/>
        ───────────────────────────────────────────────────────────────<br/>
        Generated by SpectraGuard - Voice Authenticity Detection System<br/>
        Report ID: #{record_id} | Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}<br/>
        Model: Conformer (ASVspoof 2019) | Confidence: {confidence:.1f}%<br/>
        ───────────────────────────────────────────────────────────────
        """
        
        elements.append(Paragraph(footer_text, footer_style))
        
        # Build PDF
        doc.build(elements)
        
        print(f"✓ PDF report generated: {pdf_path}")
        return pdf_path
        
    except Exception as e:
        print(f"Error generating PDF: {e}")
        import traceback
        traceback.print_exc()
        return None

'''

FIXED_DOWNLOAD_REPORT = '''@app.route("/download_report/<int:record_id>")
def download_report(record_id):
    """FULLY FIXED: Generate and download PDF report"""
    if "user" not in session:
        flash("Please login to download reports", "warning")
        return redirect("/login")

    record = get_detection_by_id(record_id)

    if not record:
        flash("Analysis not found", "error")
        return redirect("/dashboard")
    
    if record[1] != session["user_id"]:
        flash("Access denied", "error")
        return redirect("/dashboard")

    record_list = list(record)
    
    while len(record_list) < 8:
        record_list.append(None)
    
    try:
        record_list[4] = float(record_list[4])
    except:
        record_list[4] = 0.0

    details = None
    if record_list[5]:
        try:
            if isinstance(record_list[5], str):
                details = json.loads(record_list[5])
            else:
                details = record_list[5]
        except Exception as e:
            print(f"JSON parse error: {e}")
            details = None

    if details is None or 'audio_features' not in details:
        details = {
            "audio_features": {
                "duration": 0,
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "rms_energy": 0
            },
            "prediction_details": {
                "raw_score": record_list[4] / 100.0 if record_list[4] else 0,
                "confidence_score": record_list[4] / 100.0 if record_list[4] else 0,
                "threshold": THRESHOLD,
                "detection_threshold": DETECTION_THRESHOLD,
                "confirmation_threshold": CONFIRMATION_THRESHOLD,
                "model_version": "Conformer_ASVspoof2019_v1.0",
                "detection_method": "Conformer Analysis"
            }
        }

    # FIX: Get plot filename from record column 6
    plot_filename = record_list[6] if len(record_list) > 6 else None
    
    print(f"Record ID: {record_list[0]}")
    print(f"Plot filename from DB: {plot_filename}")
    
    try:
        pdf_path = create_pdf_report(tuple(record_list), details, plot_filename)
    except Exception as e:
        print(f"Error creating PDF: {e}")
        import traceback
        traceback.print_exc()
        flash("Error generating PDF report", "error")
        return redirect(f"/analysis/{record_id}")
    
    if pdf_path and os.path.exists(pdf_path):
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            prediction = record_list[3] if record_list[3] else "UNKNOWN"
            download_filename = f"SpectraGuard_Report_{prediction}_{timestamp}.pdf"
            
            response = send_file(
                pdf_path,
                as_attachment=True,
                download_name=download_filename,
                mimetype='application/pdf'
            )
            
            def cleanup():
                time.sleep(2)
                try:
                    if os.path.exists(pdf_path):
                        os.remove(pdf_path)
                        print(f"Cleaned up temp PDF: {pdf_path}")
                except Exception as e:
                    print(f"Error cleaning up temp file: {e}")
            
            threading.Thread(target=cleanup, daemon=True).start()
            
            return response
            
        except Exception as e:
            print(f"Error sending PDF: {e}")
            import traceback
            traceback.print_exc()
            flash("Error downloading PDF report", "error")
            return redirect(f"/analysis/{record_id}")
    else:
        print(f"PDF path not found or doesn't exist: {pdf_path}")
        flash("Error generating PDF report - file not created", "error")
        return redirect(f"/analysis/{record_id}")
'''

def patch_app_file(app_path='app.py'):
    """Main function to patch the app.py file"""
    print("=" * 70)
    print("SpectraGuard PDF Report Auto-Patcher")
    print("=" * 70)
    
    # Read the current file
    print(f"\nReading {app_path}...")
    with open(app_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Create backup
    backup_path = create_backup(app_path)
    
    # Replace create_pdf_report
    print("\nReplacing create_pdf_report function...")
    start, end = find_function_bounds(content, 'create_pdf_report')
    
    if start is not None:
        lines = content.split('\n')
        new_lines = lines[:start] + FIXED_CREATE_PDF_REPORT.split('\n') + lines[end:]
        content = '\n'.join(new_lines)
        print("✓ create_pdf_report replaced")
    else:
        print("✗ Could not find create_pdf_report function")
        return False
    
    # Replace download_report
    print("Replacing download_report route...")
    start, end = find_function_bounds(content, 'download_report')
    
    if start is not None:
        lines = content.split('\n')
        new_lines = lines[:start] + FIXED_DOWNLOAD_REPORT.split('\n') + lines[end:]
        content = '\n'.join(new_lines)
        print("✓ download_report replaced")
    else:
        print("✗ Could not find download_report function")
        return False
    
    # Write the patched file
    print(f"\nWriting patched file to {app_path}...")
    with open(app_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("\n" + "=" * 70)
    print("✓ PATCHING COMPLETE!")
    print("=" * 70)
    print(f"\nBackup saved to: {backup_path}")
    print("\nNext steps:")
    print("1. Restart your Flask application")
    print("2. Upload a NEW audio file (old records won't be fixed)")
    print("3. Download the PDF report for the new file")
    print("\n" + "=" * 70)
    
    return True

if __name__ == "__main__":
    import sys
    
    app_file = sys.argv[1] if len(sys.argv) > 1 else 'app.py'
    
    try:
        success = patch_app_file(app_file)
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
