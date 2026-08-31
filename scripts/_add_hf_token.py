import json

with open("WHTH_Prediction_Pipeline_Kaggle.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Find the Llama loading cell (5B.1)
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code" and "5B.1 Load Llama" in cell["source"][0]:
        llama_idx = i
        break

src = nb["cells"][llama_idx]["source"][0]

# Add HF token before loading
old = 'model_id = "meta-llama/Llama-3.1-8B"'
new = ('# HuggingFace access token (use Kaggle Secrets for production)\n'
       'import os\n'
       'os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN"  # <- put your token here or use Kaggle Secrets\n'
       '# Or set via Kaggle Secrets: Add-ons -> Secrets -> HF_TOKEN\n'
       '\n'
       'model_id = "meta-llama/Llama-3.1-8B"')

src = src.replace(old, new)

# Also add token= parameter to from_pretrained as fallback
src = src.replace(
    'trust_remote_code=True,',
    'token=os.environ.get("HF_TOKEN"),\n'
    '        trust_remote_code=True,'
)

nb["cells"][llama_idx]["source"] = [src]
print(f"Added HF token to cell {llama_idx} (5B.1 Load Llama)")

with open("WHTH_Prediction_Pipeline_Kaggle.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Saved.")
