"""Interactive four-book app with API composition; separate from frozen evaluations."""
import os
from pathlib import Path
from dotenv import dotenv_values
from evals.pdf_phase8_four_pdf.config import ROOT,PORT,configure

def main():
    saved={k:v for k,v in os.environ.items()if k.startswith(('LLM_','GROQ_','OPENROUTER_'))}
    configure()
    values={k:v for k,v in dotenv_values(ROOT/'.env').items()if v and k.startswith(('LLM_','GROQ_','OPENROUTER_'))}
    os.environ.update(values);os.environ.update(saved)
    os.environ['API_ANSWER_COMPOSITION_ENABLED']='true'
    os.environ['API_DOCUMENT_REWRITE_ENABLED']='true'
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=PORT)

if __name__=='__main__':main()
