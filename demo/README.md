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

## Deploy on Streamlit Community Cloud
The adapters are not in Git, so the cloud app downloads them from a private Hugging Face model repo.

1. Upload `Stage4_CPT.zip` and `cpt_sft_adapter.zip` to a **private** Hugging Face model repo.
2. Create a Hugging Face access token with **read** permission.
3. In Streamlit Cloud, open the app's **Settings → Secrets** and add:

   ```toml
   ADAPTER_REPO = "your-username/your-adapter-repo"
   HF_TOKEN = "hf_..."
   ```

4. Reboot the app. The first start downloads the adapters and the base model.

The app checks each downloaded adapter's SHA-256 before using it. On CPU it loads the model in bfloat16, which keeps peak memory near 1.3 GB, inside the free tier's limit.

## Suggested walkthrough
1. Click the English and Urdu examples. Each question is answered on its own, because the model was trained on single question–answer pairs.
2. Show a translation and a summary.
3. Switch **Answer style** to *Raw greedy* to show the stopping problem openly.
4. Open the **Results** tab.

### Optional translation comparison

For simple English-to-Urdu requests such as “Translate into Urdu: We like books”, the demo displays a separate rule-based translation below the original model output. It combines a small offline dictionary with Urdu grammar patterns. It covers preferences and a limited set of ongoing activities. Unrecognized inputs show only the model answer. Disable the sidebar comparison for model-only tests. This aid does not contribute to any reported score.

The optional three-example mode supplies fixed translation examples to Qwen for explicit English-to-Urdu requests. It is off by default. Compare the same request with and without it. Improvements have not been established.
