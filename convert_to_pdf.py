"""
Convert the Markdown report to PDF
Requires: pip install markdown pdfkit
Also requires wkhtmltopdf: https://wkhtmltopdf.org/downloads.html
"""

import markdown
import pdfkit
from pathlib import Path

def convert_markdown_to_pdf():
    """Convert FINAL_REPORT.md to PDF"""
    
    # Read markdown file
    with open('FINAL_REPORT.md', 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Convert markdown to HTML
    html_content = markdown.markdown(md_content, extensions=['tables', 'fenced_code'])
    
    # Add CSS styling
    styled_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            body {{
                font-family: 'Arial', sans-serif;
                line-height: 1.6;
                max-width: 900px;
                margin: 0 auto;
                padding: 20px;
                color: #333;
            }}
            h1 {{
                color: #2c3e50;
                border-bottom: 3px solid #3498db;
                padding-bottom: 10px;
            }}
            h2 {{
                color: #34495e;
                border-bottom: 2px solid #95a5a6;
                padding-bottom: 8px;
                margin-top: 30px;
            }}
            h3 {{
                color: #7f8c8d;
                margin-top: 20px;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 20px 0;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 12px;
                text-align: left;
            }}
            th {{
                background-color: #3498db;
                color: white;
            }}
            tr:nth-child(even) {{
                background-color: #f2f2f2;
            }}
            code {{
                background-color: #f4f4f4;
                padding: 2px 6px;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
            }}
            pre {{
                background-color: #f4f4f4;
                padding: 15px;
                border-radius: 5px;
                overflow-x: auto;
            }}
            img {{
                max-width: 100%;
                height: auto;
                margin: 20px 0;
                border: 1px solid #ddd;
                border-radius: 5px;
            }}
            .page-break {{
                page-break-after: always;
            }}
        </style>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # Save HTML
    with open('FINAL_REPORT.html', 'w', encoding='utf-8') as f:
        f.write(styled_html)
    
    print("✓ HTML file created: FINAL_REPORT.html")
    
    # Convert to PDF (requires wkhtmltopdf)
    try:
        options = {
            'page-size': 'A4',
            'margin-top': '20mm',
            'margin-right': '20mm',
            'margin-bottom': '20mm',
            'margin-left': '20mm',
            'encoding': 'UTF-8',
            'enable-local-file-access': None
        }
        
        pdfkit.from_file('FINAL_REPORT.html', 'FINAL_REPORT.pdf', options=options)
        print("✓ PDF file created: FINAL_REPORT.pdf")
        
    except Exception as e:
        print(f"⚠ Could not create PDF: {e}")
        print("\nTo create PDF, install wkhtmltopdf:")
        print("  Windows: https://wkhtmltopdf.org/downloads.html")
        print("  Then run: pip install pdfkit")
        print("\nAlternatively, open FINAL_REPORT.html in browser and print to PDF")

if __name__ == "__main__":
    print("Converting Markdown report to PDF...")
    convert_markdown_to_pdf()
    print("\nDone!")
