import fitz  # PyMuPDF
import io
import os

def extract_formulas_from_bytes(pdf_bytes, output_folder="output_formulas"):
    """
    Extracts lines of text that look like formulas/equations and saves them to a text file.
    """
    if not pdf_bytes:
        print("[formulas] No data to process.")
        return

    os.makedirs(output_folder, exist_ok=True)
    print("[formulas] Starting formula extraction...")

    try:
        pdf_stream = io.BytesIO(pdf_bytes)
        doc = fitz.open(stream=pdf_stream, filetype="pdf")
        
        extracted_formulas = []
        
        # Heuristic keywords from your notebook
        math_indicators = ["(", ")", "sqrt", "/", "Q", "K", "V", "sin", "cos", "theta"]

        for page_num, page in enumerate(doc):
            text = page.get_text()
            lines = text.split("\n")
            
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                
                # Check if this line looks like the start of a formula
                if "=" in line and any(x in line for x in math_indicators):
                    formula_parts = [line]
                    
                    # Look ahead to see if the formula continues on next lines
                    # Formulas often continue if next line has math symbols but no "="
                    j = i + 1
                    while j < len(lines) and j < i + 3:  # Check up to 2 more lines
                        next_line = lines[j].strip()
                        # If next line has math symbols but no "=", it might be continuation
                        if next_line and any(x in next_line for x in math_indicators) and "=" not in next_line:
                            # Check if it looks like formula continuation (has math symbols, not just text)
                            if any(char in next_line for char in ["(", ")", "/", "^", "√", "+", "-", "*"]):
                                formula_parts.append(next_line)
                                j += 1
                            else:
                                break
                        else:
                            break
                    
                    # Combine multi-line formula
                    complete_formula = " ".join(formula_parts)
                    extracted_formulas.append(f"Page {page_num + 1}: {complete_formula}")
                    i = j  # Skip the lines we've already processed
                else:
                    i += 1

        # Save to file
        output_path = os.path.join(output_folder, "extracted_formulas.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            for item in extracted_formulas:
                f.write(item + "\n")

        print(f"[formulas] Extracted {len(extracted_formulas)} potential formulas to '{output_path}'.")
        return extracted_formulas

    except Exception as e:
        print(f"[formulas] Error extracting formulas: {e}")
        return []