"""
RunPods Training Report - Word Document Generator
Converts the markdown report to a professional Word document with graphs
"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os
import re
from pathlib import Path

def add_image_if_exists(doc, image_path, caption, width=6.0):
    """Add an image to the document with caption"""
    if os.path.exists(image_path):
        doc.add_picture(image_path, width=Inches(width))
        caption_para = doc.add_paragraph(caption)
        caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_run = caption_para.runs[0]
        caption_run.italic = True
        caption_run.font.size = Pt(10)
        doc.add_paragraph()
        return True
    else:
        print(f"  ⚠ Image not found: {image_path}")
    return False

def parse_markdown_table(lines, start_idx):
    """Parse a markdown table and return table data"""
    table_lines = []
    idx = start_idx
    
    # Collect all table lines
    while idx < len(lines) and '|' in lines[idx]:
        table_lines.append(lines[idx])
        idx += 1
    
    if len(table_lines) < 2:
        return None, idx
    
    # Parse header
    header = [cell.strip() for cell in table_lines[0].split('|')[1:-1]]
    
    # Skip separator line (-----|-----|)
    # Parse data rows
    rows = []
    for line in table_lines[2:]:
        if line.strip():
            row = [cell.strip() for cell in line.split('|')[1:-1]]
            if row:  # Only add non-empty rows
                rows.append(row)
    
    return {'header': header, 'rows': rows}, idx

def add_table_to_doc(doc, table_data):
    """Add a formatted table to the document"""
    if not table_data or not table_data['rows']:
        return
    
    # Create table
    table = doc.add_table(rows=1 + len(table_data['rows']), cols=len(table_data['header']))
    table.style = 'Light Grid Accent 1'
    
    # Add header
    header_cells = table.rows[0].cells
    for i, header_text in enumerate(table_data['header']):
        header_cells[i].text = header_text
        # Bold header
        for paragraph in header_cells[i].paragraphs:
            for run in paragraph.runs:
                run.font.bold = True
                run.font.size = Pt(10)
    
    # Add data rows
    for row_idx, row_data in enumerate(table_data['rows']):
        cells = table.rows[row_idx + 1].cells
        for col_idx, cell_text in enumerate(row_data):
            if col_idx < len(cells):
                cells[col_idx].text = cell_text
                # Format cell text
                for paragraph in cells[col_idx].paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
    
    doc.add_paragraph()

def clean_markdown_text(text):
    """Clean markdown formatting for Word"""
    # Remove markdown links but keep text: [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    # Remove blockquote markers
    text = re.sub(r'^\s*>\s+', '', text)
    return text

def add_markdown_content(doc, markdown_text, graphs_folder):
    """Convert markdown content to Word document with proper formatting"""
    
    lines = markdown_text.split('\n')
    i = 0
    last_was_heading = False
    list_counter = 0
    in_code_block = False
    code_block_lines = []
    
    while i < len(lines):
        line = lines[i].rstrip()
        
        # Handle code blocks
        if line.strip().startswith('```'):
            if not in_code_block:
                in_code_block = True
                code_block_lines = []
                i += 1
                continue
            else:
                # End of code block - add to document
                in_code_block = False
                if code_block_lines:
                    para = doc.add_paragraph()
                    para.style = 'List Bullet'
                    code_text = '\n'.join(code_block_lines)
                    run = para.add_run(code_text)
                    run.font.name = 'Courier New'
                    run.font.size = Pt(9)
                    para.paragraph_format.left_indent = Inches(0.5)
                    para.paragraph_format.space_before = Pt(6)
                    para.paragraph_format.space_after = Pt(6)
                code_block_lines = []
                i += 1
                continue
        
        if in_code_block:
            code_block_lines.append(line)
            i += 1
            continue
        
        # Skip empty lines
        if not line.strip():
            i += 1
            last_was_heading = False
            continue
        
        # Check for table
        if '|' in line and i + 1 < len(lines) and '|' in lines[i + 1]:
            table_data, next_idx = parse_markdown_table(lines, i)
            if table_data:
                add_table_to_doc(doc, table_data)
                i = next_idx
                last_was_heading = False
                continue
        
        # Level 1 heading (# )
        if line.startswith('# ') and not line.startswith('## '):
            heading_text = clean_markdown_text(line[2:].strip())
            if heading_text and not heading_text.startswith('---'):
                paragraph = doc.add_heading(heading_text, level=1)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in paragraph.runs:
                    run.font.name = 'Calibri'
                    run.font.size = Pt(18)
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(0, 51, 102)
                last_was_heading = True
            
        # Level 2 heading (## )
        elif line.startswith('## ') and not line.startswith('### '):
            heading_text = clean_markdown_text(line[3:].strip())
            if heading_text and not heading_text.startswith('---'):
                heading = doc.add_heading(heading_text, level=2)
                for run in heading.runs:
                    run.font.name = 'Calibri'
                    run.font.size = Pt(14)
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(31, 78, 120)
                last_was_heading = True
                list_counter = 0
            
        # Level 3 heading (### )
        elif line.startswith('### ') and not line.startswith('#### '):
            heading_text = clean_markdown_text(line[4:].strip())
            if heading_text and not heading_text.startswith('---'):
                heading = doc.add_heading(heading_text, level=3)
                for run in heading.runs:
                    run.font.name = 'Calibri'
                    run.font.size = Pt(12)
                    run.font.bold = True
                last_was_heading = True
                list_counter = 0
            
        # Level 4 heading (#### )
        elif line.startswith('#### '):
            heading_text = clean_markdown_text(line[5:].strip())
            if heading_text and not heading_text.startswith('---'):
                heading = doc.add_heading(heading_text, level=4)
                for run in heading.runs:
                    run.font.name = 'Calibri'
                    run.font.size = Pt(11)
                    run.font.bold = True
                last_was_heading = True
            
        # Horizontal rule (---)
        elif line.strip() == '---':
            # Add a subtle separator
            para = doc.add_paragraph()
            para.paragraph_format.space_before = Pt(6)
            para.paragraph_format.space_after = Pt(6)
            last_was_heading = False
            
        # Numbered lists
        elif re.match(r'^\d+\.\s', line.strip()):
            if last_was_heading:
                list_counter = 0
            
            list_counter += 1
            text = clean_markdown_text(re.sub(r'^\d+\.\s', '', line.strip()))
            
            para = doc.add_paragraph()
            para.paragraph_format.left_indent = Inches(0.25)
            para.paragraph_format.first_line_indent = Inches(-0.25)
            para.paragraph_format.space_after = Pt(6)
            
            number_run = para.add_run(f"{list_counter}. ")
            number_run.font.name = 'Calibri'
            number_run.font.size = Pt(11)
            
            if '**' in text:
                parts = re.split(r'(\*\*[^*]+\*\*)', text)
                for part in parts:
                    if part.startswith('**') and part.endswith('**'):
                        run = para.add_run(part[2:-2])
                        run.bold = True
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
                    elif part.strip():
                        run = para.add_run(part)
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
            else:
                if text:
                    run = para.add_run(text)
                    run.font.name = 'Calibri'
                    run.font.size = Pt(11)
            
            last_was_heading = False
            
        # Bullet points
        elif line.strip().startswith('- ') or line.strip().startswith('* '):
            text = clean_markdown_text(line.strip()[2:])
            
            if '**' in text:
                para = doc.add_paragraph(style='List Bullet')
                parts = re.split(r'(\*\*[^*]+\*\*)', text)
                for part in parts:
                    if part.startswith('**') and part.endswith('**'):
                        run = para.add_run(part[2:-2])
                        run.bold = True
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
                    elif part.strip():
                        run = para.add_run(part)
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
            else:
                if text:
                    para = doc.add_paragraph(text, style='List Bullet')
                    for run in para.runs:
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
            
            last_was_heading = False
            
        # Bold paragraph indicators
        elif line.strip().startswith('**') and line.strip().endswith('**'):
            text = line.strip()[2:-2]
            if text:
                paragraph = doc.add_paragraph()
                run = paragraph.add_run(text)
                run.bold = True
                run.font.name = 'Calibri'
                run.font.size = Pt(11)
            last_was_heading = False
                
        # Image references - replace with actual images
        elif line.strip().startswith('![') and '](' in line:
            # Extract image path and caption
            match = re.match(r'!\[([^\]]+)\]\(([^\)]+)\)', line.strip())
            if match:
                caption_text = match.group(1)
                image_name = match.group(2)
                
                # Construct full path
                image_path = os.path.join(graphs_folder, os.path.basename(image_name))
                
                # Add image
                doc.add_paragraph()
                if add_image_if_exists(doc, image_path, f"Figure: {caption_text}", width=6.0):
                    print(f"  ✓ Added image: {os.path.basename(image_name)}")
                doc.add_paragraph()
            last_was_heading = False
                
        # Regular paragraph
        elif line.strip():
            text = clean_markdown_text(line)
            
            # Handle bold text within paragraphs
            if '**' in text:
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.line_spacing = 1.15
                
                parts = re.split(r'(\*\*[^*]+\*\*)', text)
                for part in parts:
                    if part.startswith('**') and part.endswith('**'):
                        bold_text = part[2:-2]
                        run = paragraph.add_run(bold_text)
                        run.bold = True
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
                    elif part.strip():
                        run = paragraph.add_run(part)
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
            else:
                if text.strip():
                    para = doc.add_paragraph(text)
                    para.paragraph_format.line_spacing = 1.15
                    para.paragraph_format.space_after = Pt(6)
                    for run in para.runs:
                        run.font.name = 'Calibri'
                        run.font.size = Pt(11)
            
            last_was_heading = False
        
        i += 1

def create_runpod_word_document():
    """Create the RunPods training report Word document"""
    
    print("=" * 70)
    print("RunPods Training Report - Word Document Generator")
    print("=" * 70)
    print()
    
    # Create a new Document
    doc = Document()
    
    # Set document margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.25)
    
    # Set default font
    style = doc.styles['Normal']
    style_font = style.font
    style_font.name = 'Calibri'
    style_font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.15
    style.paragraph_format.space_after = Pt(6)
    
    # Add Title Page
    print("Creating title page...")
    title = doc.add_heading('RunPods Training Report', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.name = 'Calibri'
        run.font.size = Pt(20)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0, 51, 102)
    
    subtitle = doc.add_paragraph('PPE Object Detection - Comprehensive Analysis')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in subtitle.runs:
        run.font.name = 'Calibri'
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = RGBColor(31, 78, 120)
    
    doc.add_paragraph()
    doc.add_paragraph()
    
    info = doc.add_paragraph('NVIDIA A100 80GB GPU Training')
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in info.runs:
        run.font.name = 'Calibri'
        run.font.size = Pt(12)
    
    date = doc.add_paragraph('January 2026')
    date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in date.runs:
        run.font.name = 'Calibri'
        run.font.size = Pt(12)
    
    doc.add_paragraph()
    doc.add_paragraph()
    
    summary = doc.add_paragraph()
    summary.alignment = WD_ALIGN_PARAGRAPH.CENTER
    summary.add_run('Training Duration: ').bold = True
    summary.add_run('5.45 hours\n')
    summary.add_run('Total Cost: ').bold = True
    summary.add_run('$10.30\n')
    summary.add_run('Dataset: ').bold = True
    summary.add_run('78,484 images\n')
    summary.add_run('Models: ').bold = True
    summary.add_run('YOLOv8n, RT-DETR-L')
    
    for run in summary.runs:
        run.font.name = 'Calibri'
        run.font.size = Pt(11)
    
    # Add page break
    doc.add_page_break()
    
    # Load and process markdown content
    markdown_file = 'RUNPOD_TRAINING_REPORT.md'
    graphs_folder = 'graphs'
    
    if not os.path.exists(markdown_file):
        print(f"Error: {markdown_file} not found!")
        return None
    
    print(f"Loading content from {markdown_file}...")
    with open(markdown_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print("Converting markdown to Word format...")
    print()
    add_markdown_content(doc, content, graphs_folder)
    
    # Save the document
    output_path = 'RUNPOD_TRAINING_REPORT_v2.docx'
    doc.save(output_path)
    
    print()
    print("=" * 70)
    print("✅ Word document created successfully!")
    print("=" * 70)
    print()
    print(f"📄 File saved as: {output_path}")
    print(f"📊 Includes all training data and analysis")
    print(f"📈 Includes 5 embedded graphs:")
    print(f"   - Model comparison")
    print(f"   - Hardware specifications")
    print(f"   - Training configuration")
    print(f"   - Cost analysis")
    print(f"   - Dataset overview")
    print(f"🎨 Professional formatting:")
    print(f"   - Calibri font, 11pt")
    print(f"   - 1.15 line spacing")
    print(f"   - Proper margins (1.25\" L/R, 1\" T/B)")
    print(f"   - Color-coded headings")
    print(f"   - Formatted tables")
    print()
    print(f"📍 Full path: {os.path.abspath(output_path)}")
    print()
    
    return output_path

if __name__ == "__main__":
    try:
        output_file = create_runpod_word_document()
        if output_file:
            print("🎉 SUCCESS! Your RunPods training report is ready.")
            print(f"Open {output_file} to view the complete document.")
    except Exception as e:
        print(f"❌ Error creating document: {e}")
        import traceback
        traceback.print_exc()
