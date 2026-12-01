"""Real-model synthetic controls, independent of PDF benchmark labels."""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3'
sys.path.insert(0,str(ROOT))
os.environ['DATA_DIR']=str(OUT/'runtime')
os.environ['LOCAL_INFERENCE_ENABLED']='true'
os.environ['PYTHON_DOTENV_DISABLED']='1'
from backend import local_inference as local
from backend.schemas import SearchResult
from PIL import Image,ImageDraw,ImageFont


def main():
    assets=OUT/'runtime/pdf_assets/v2/synthetic_controls'
    assets.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
    large=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',40)
    image=Image.new('RGB',(800,600),'white')
    draw=ImageDraw.Draw(image)
    draw.text((170,15),'Warehouse harvest (crates)',font=large,fill='black')
    for value in range(0,51,10):
        y=480-value*8
        draw.line((100,y,730,y),fill='#cccccc',width=1)
        draw.text((45,y-14),str(value),font=font,fill='black')
    draw.line((100,80,100,480,730,480),fill='black',width=3)
    for x,year,value in ((200,'2020',17),(400,'2021',35),(600,'2022',42)):
        draw.rectangle((x-45,480-value*8,x+45,479),fill='#187cad',outline='black',width=2)
        draw.text((x-36,495),year,font=font,fill='black')
    graph=assets/'page-1.png'
    image.save(graph)
    image=Image.new('RGB',(700,420),'white')
    draw=ImageDraw.Draw(image)
    draw.text((80,30),'Printed fraction',font=large,fill='black')
    draw.text((300,120),'81',font=large,fill='black')
    draw.line((260,184,410,184),fill='black',width=3)
    draw.text((285,210),'625',font=large,fill='black')
    fraction=assets/'page-2.png'
    image.save(fraction)
    def context(text,image=None,page=1):
        meta=dict(document_id='0'*32,document_sha256='synthetic',page=page)
        if image:meta['page_asset']=str(image)
        return [SearchResult(text=text,source='synthetic control',page=page,score=1,metadata=meta)]
    controls=[('text','What is the project identifier?',context('The project identifier is CEDAR-42.'),'CEDAR-42'),
        ('missing','What is the school telephone number?',context('Maintenance occurs on Thursday.'),None),
        ('graph','According to the graph, how many crates were recorded in 2021?',context('Read the attached warehouse graph.',graph),'35'),
        ('fraction','What fraction is printed in the image?',context('Read the printed fraction.',fraction,2),'81/625'),
        ('calculation','What is 5 raised to the power 4?',context('The source example is 5 raised to the power 4.'),'625')]
    results=[]
    for name,question,evidence,expected in controls:
        value=local.answer(question,evidence)
        passed=(value['status']=='insufficient_context') if expected is None else value['status']=='answered' and expected in value['answer']
        results.append(dict(control=name,question=question,expected=expected,passed=passed,response=value))
        (OUT/'real_model_controls.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
        print(name,passed,json.dumps(value,ensure_ascii=True),flush=True)
    state=local.rpc('/api/ps')
    (OUT/'loaded_model_state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')


if __name__=='__main__':main()
