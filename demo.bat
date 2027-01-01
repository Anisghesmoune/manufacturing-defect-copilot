@echo off
setlocal
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
  echo Creation de l'environnement Python...
  py -3 -m venv .venv || goto :failed
  .venv\Scripts\python -m pip install -r requirements.txt || goto :failed
)

where ollama >nul 2>nul
if errorlevel 1 (
  echo ATTENTION : Ollama n'est pas installe. Voir ui\README.md. Les passages SOP seront recopies sans redaction.
) else (
  ollama list | findstr /c:"qwen2.5:3b-instruct-q8_0" >nul || ollama pull qwen2.5:3b-instruct-q8_0
)

set INSPECTRA_DEMO=
if not exist models_artifacts\vision\efficientnet_b0_v5\efficientnet_b0.onnx set INSPECTRA_DEMO=1
if not exist models_artifacts\nlp\xlm_roberta_v2\nlp_multitask_int8.onnx set INSPECTRA_DEMO=1
if not exist models_artifacts\rag\pcb_sop_v2_e5_small\index_meta.json set INSPECTRA_DEMO=1
if defined INSPECTRA_DEMO echo Poids vision ou NLP, ou index RAG, absents : ces briques seront simulees, et signalees a l'ecran.

start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
.venv\Scripts\python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
goto :eof

:failed
echo L'installation a echoue. Lire le message ci-dessus.
pause
