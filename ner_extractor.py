import requests
import gradio as gr

# DeepSeek API URL
OLLAMA_URL = "http://localhost:11434/api/generate"

def extract_named_entities(text):
    """
    Uses DeepSeek AI to identify named entities (people, organizations, locations, dates).
    """
    if not text.strip():
        return []

    prompt = f"Extract named entities (Person, Organization, Location, Date). Return them in JSON list format with keys: text and label.\n\nText: {text}"

    payload = {
        "model": "deepseek-r1",
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)

    if response.status_code == 200:
        raw = response.json().get("response", "")
        
        # 🛠️ Fallback: If model didn’t return JSON, just split words
        entities = []
        try:
            import json
            data = json.loads(raw)
            # expecting: [{"text": "Google", "label": "ORG"}, ...]
            for item in data:
                entities.append((item["text"], item["label"]))
        except Exception:
            # fallback safe output
            entity_list = [e.strip() for e in raw.replace("\n", ",").split(",") if e.strip()]
            entities = [(e, "Entity") for e in entity_list]

        return entities
    else:
        return [("Error: " + response.text, "Error")]

# ------------------- UI -------------------
with gr.Blocks() as demo:
    gr.Markdown("## ⚡ AI-Powered Named Entity Recognition (NER)")

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(lines=8, placeholder="Type or paste text here...", label="Input Paragraph")
            submit_btn = gr.Button("🚀 Extract Entities")
        
        with gr.Column():
            output = gr.HighlightedText(
                label="Entities",
                combine_adjacent=True,
                color_map={"PERSON": "yellow", "ORG": "cyan", "LOC": "lightgreen", "DATE": "orange", "Entity": "pink", "Error": "red"}
            )

    submit_btn.click(fn=extract_named_entities, inputs=text_input, outputs=output)

if __name__ == "__main__":
    demo.launch()
