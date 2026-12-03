# AI Mock Evaluator Lite

A lower-cost redesign of [ai-mock-evaluator](https://github.com/Atharvichewale/ai-mock-evaluator) that grades
handwritten mock-test answer sheets **on CPU only**, with **open-source models only** and **no vector database**.

> Work in progress. See [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md) for the plan, decisions and status.
> The full README (architecture diagram, trade-offs, risks, results) comes with step 11.

## Quick start (MOCK mode, no models, laptop CPU)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-mock.txt
$env:MOCK_MODELS="1"
python scripts/build_key.py     # data/answer_key.json from the dataset files
pytest
```
