# Live demo: bilingual Urdu / English chat

## Set up (once)
From the repository root, in PowerShell:

```powershell
python -m venv demo\.venv
demo\.venv\Scripts\python -m pip install -r demo\requirements.txt
```

## Add the trained adapters
The weights are private and not in Git. Put these two files in `demo/adapters/`:

- `Stage4_CPT.zip` (Stage 2 80/20 CPT adapter)
- `cpt_sft_adapter.zip` (SFT adapter trained on top of it)

The app unpacks them and checks their SHA-256 against `stage4/decoding.py`. The direct SFT adapter is optional and enables a comparison. Without any adapter only the untrained base model is offered.

## Run

```powershell
demo\.venv\Scripts\streamlit run demo\app.py
```

Open http://localhost:8501. The first run downloads the base model (about 1 GB) to `demo/.cache/`. It runs on CPU, or on a GPU if PyTorch can see one.

## Suggested walkthrough
1. Click the English and Urdu examples. Each question is answered on its own, because the model was trained on single question–answer pairs.
2. Show a translation and a summary.
3. Switch **Answer style** to *Raw greedy* to show the stopping problem openly.
4. Open the **Results** tab.
