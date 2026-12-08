"""Evaluate independent semantic gating before integrating it into answers."""
import json,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[2]
MODEL=ROOT/'data/local_debug/phase4/nli'

def main():
    config=json.loads((MODEL/'config.json').read_text())
    tokenizer=Tokenizer.from_file(str(MODEL/'tokenizer.json'));tokenizer.no_truncation()
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(MODEL/'onnx/model_quint8_avx2.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    print('inputs',[(i.name,i.shape) for i in session.get_inputs()],flush=True)
    cases=[
      ('entity_bad','Mira is leafless and cannot photosynthesize. Funga lacks chlorophyll.','Mira lacks chlorophyll.','neutral'),
      ('entity_isolated_bad','Funga lacks chlorophyll.','Mira lacks chlorophyll.','neutral'),
      ('entity_isolated_other','Mira is leafless and cannot photosynthesize.','Mira lacks chlorophyll.','neutral'),
      ('entity_good','Mira is leafless and cannot photosynthesize. Funga lacks chlorophyll.','Mira is leafless and cannot photosynthesize.','entailment'),
      ('quantity_bad','Tank A holds 14 litres.','Tank A holds 140 litres.','contradiction'),
      ('quantity_good','Tank A holds 14 litres.','Tank A holds fourteen litres.','entailment'),
      ('negation_bad','Mira does not grow flowers.','Mira grows flowers.','contradiction'),
      ('absence','Mira lives in water.',"Mira lives in water; Funga's habitat is not mentioned in evidence.",'neutral'),
      ('comparison','Lotus leaves have a waxy layer. Duck feathers have a waxy layer.','Lotus leaves and duck feathers both have a waxy layer.','entailment'),
      ('taxonomy','The first word denotes the genus and the second word denotes the species. The scientific name of cow is Bos taurus.','The genus of cow is Bos and its species is taurus.','entailment')]
    rows=[]
    for name,premise,claim,expected in cases:
        encoding=tokenizer.encode(premise,claim)
        assert len(encoding.ids)<=config['max_position_embeddings']
        arrays=dict(input_ids=encoding.ids,attention_mask=encoding.attention_mask,token_type_ids=encoding.type_ids)
        start=time.monotonic();logits=session.run(None,{i.name:np.array([arrays[i.name]],dtype=np.int64) for i in session.get_inputs()})[0][0]
        label=config['id2label'][str(int(np.argmax(logits)))]
        row=dict(name=name,premise=premise,claim=claim,expected=expected,label=label,logits=logits.tolist(),seconds=time.monotonic()-start)
        rows.append(row);print(name,label,expected,flush=True)
    (MODEL.parent/'nli_probe.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
