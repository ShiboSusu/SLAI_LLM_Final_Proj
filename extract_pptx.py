import sys
from pptx import Presentation

def extract_text(pptx_path):
    prs = Presentation(pptx_path)
    text_runs = []
    for i, slide in enumerate(prs.slides):
        text_runs.append(f"--- Slide {i+1} ---")
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text_runs.append(shape.text)
    return "\n".join(text_runs)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_pptx.py <path_to_pptx>")
        sys.exit(1)
    print(extract_text(sys.argv[1]))
