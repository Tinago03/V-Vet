# V-Vet Symptom Extraction

`POST /extract` uses OpenAI to extract nine predefined animal signs from farmer messages.

## Run and test

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENAI_API_KEY = Read-Host 'OpenAI API key' -MaskInput
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8001
```

### Linux (Bash)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
read -rsp 'OpenAI API key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
.venv/bin/python -m uvicorn main:app --reload --port 8001
```

Run offline tests on Linux with `.venv/bin/python -m unittest -v`.

Keep your API key out of Git. Open http://127.0.0.1:8001/docs and try `POST /extract` with `{"message":"There's foam coming from her nose and she can't get up."}`. Expect two findings and `escalate: true`.

Run offline tests with `.\.venv\Scripts\python.exe -m unittest -v`. The tests mock OpenAI and require no API key.

## Design and evaluation

The model returns only mentioned signs with verbatim quotes. Explicit denials are `no`, and uncertainty is `not_sure`. Python validates the output and escalates when froth, inability to stand, or a cloudy eye is `yes` or `not_sure`.

To measure accuracy, use veterinary-labeled English, Shona, and mixed-language messages. Track precision and recall by sign and value, plus missed escalations. With more time, I?d add regression cases from reviewer feedback and a manual review path for failed extractions.

