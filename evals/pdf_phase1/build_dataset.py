"""Author evaluation fixtures, expand duplicate evidence and freeze explicit splits."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/local_debug/phase1'
HERE = Path(__file__).parent
manifest = json.loads((OUT / 'corpus_manifest.json').read_text(encoding='utf-8'))
pages = {p['page_id']: p for d in manifest for p in d['pages']}
aliases = {p['page_id']: [p['page_id']] for d in manifest for p in d['pages']}
for group in json.loads((OUT / 'duplicate_pages.json').read_text()):
    for page in group:
        aliases[page] = group


def evidence(document, page, region='supporting passage/table/figure'):
    record = pages[f'pdf_{document}:{page}']
    equivalent = [{'document': int(v.split(':')[0].split('_')[1]), 'page': int(v.split(':')[1])}
                  for v in aliases[record['page_id']]]
    printed = page - 10 if document in (1, 2, 4) and 11 <= page <= (20 if document == 2 else 114) else page + 42 if document == 3 else page + 45 if document == 5 else None
    boxes = {(1,1):[.05,.23,.35,.48],(1,11):[.08,.72,.96,.87],(1,12):[.03,.02,.98,.53],
             (1,13):[.03,.03,.98,.33],(1,14):[.30,.04,.98,.30],(1,15):[.03,.03,.98,.34],
             (1,16):[.03,.02,.98,.72],(1,18):[.03,.01,.98,.98],(1,19):[.05,.02,.67,.30],
             (2,11):[.04,.15,.98,.93],(2,12):[.03,.55,.98,.87],(2,13):[.03,.34,.98,.98],
             (3,1):[.03,.04,.98,.96],(3,2):[.03,.04,.98,.67],
             (4,31):[.03,.02,.98,.38],(4,61):[.04,.20,.98,.96],(4,73):[.03,.15,.98,.93],
             (4,74):[.03,.01,.98,.28],(4,75):[.03,.01,.98,.30],(4,76):[.03,.35,.98,.80],
             (4,77):[.03,.32,.98,.75],(4,80):[.03,.07,.98,.48],(4,81):[.03,.02,.98,.56],
             (4,82):[.03,.60,.98,.98],(4,91):[.03,.05,.98,.23],(4,94):[.03,.05,.98,.38],
             (4,100):[.03,.05,.98,.26],(4,105):[.03,.18,.98,.53],(4,107):[.03,.02,.98,.93],
             (4,108):[.03,.02,.98,.97],(4,116):[.03,.45,.98,.98],
             (5,1):[.03,.05,.98,.96],(5,2):[.03,.20,.98,.58],(5,6):[.03,.35,.98,.97],
             (5,8):[.03,.02,.98,.43],(5,9):[.03,.20,.98,.97],(5,10):[.03,.35,.98,.69],(5,12):[.03,.02,.98,.46]}
    bbox = boxes[(document,page)]
    if (document,page)==(1,18):
        bbox = [.03,.02,.98,.32] if 'Darwin' in region else [.03,.57,.98,.98]
    if (document,page)==(5,1) and '7.1' in region:
        bbox=[.03,.08,.98,.32]
    return {'document': document, 'page': page, 'printed_page_label': str(printed) if printed else None,
            'region': region, 'bbox_normalized': bbox,
            'equivalent_refs': equivalent, 'page_cluster': record['fingerprint'],
            'verification': 'source_render_and_native_text_review'}


cases = []


def add(id, split, category, doc, question, expected, refs=(), facts=None, reasoning=None, negative_reason=None):
    cases.append({'id': id, 'split': split, 'category': category,
                  'difficulty': 'hard' if category in ('visual', 'multi_passage') else 'medium' if category in ('math', 'table') else 'basic',
                  'scope_document': doc, 'question': question, 'answerable': category != 'unanswerable',
                  'expected_answer': expected, 'acceptable_equivalents': 'Semantically equivalent wording; exact mathematical equivalence and stated units required.',
                  'required_facts': facts or [expected], 'evidence': [evidence(*r) for r in refs],
                  'reasoning': reasoning, 'unanswerable_rationale': negative_reason,
                  'rubric': {'full_credit': 'All required facts address the question, with no material error or unsupported addition.',
                             'partial_credit': 'At least one required fact correct; remaining facts omitted, without contradiction.',
                             'fail': 'Wrong quantity/entity/relation, irrelevant source excerpt, unsupported inference, or refusal of an answerable question.',
                             'grounding': 'Each factual answer claim must be entailed by its actual cited passage; source existence alone is insufficient.'},
                  'likely_failure': {'text': 'Wrong passage or fragmented/irrelevant extraction.', 'table': 'Wrong row/header or blank interpreted as data.',
                                     'math': 'Flattened notation, incorrect arithmetic, units or entity binding.', 'visual': 'Axis labels mistaken for bar/diagram meaning; no vision model.',
                                     'multi_passage': 'One required premise omitted or sources combined incorrectly.',
                                     'unanswerable': 'Answer copied from a related but non-answering passage.'}[category]})


old_expected = {
's01':'Lotus has fibrous roots.', 's02':'The lotus stem is hollow and flexible.',
's03':'Lotus leaves are large and round with a waxy layer.', 's04':'Dodder is leafless and cannot perform photosynthesis.',
's05':'Webbed toes let frogs and ducks use their legs like oars.', 's06':'Charles Darwin.',
's07':'Canis lupus familiaris, as printed in the source table.', 's08':'Bos taurus.', 's09':'Sorghum bicolor.',
's10':'The PDF does not identify such a spacecraft or give its serial number.',
'm01':'The incentre (incenter).', 'm02':'The circumcentre (circumcenter).', 'm03':'Two equal parts.',
'm04':'XY is 6 cm.', 'm05':'YZ is 4 cm.', 'm06':'XY is the longest side.',
'm07':'The PDF does not identify its owner or give a student home address.',
'i01':'Base 5; index/exponent 4.', 'i02':'625.', 'i03':'The square of the number.', 'i04':'The cube of the number.',
'i05':'81.', 'i06':'81/2401.', 'i07':'No result for a student named Rohan is supplied.',
'b01':'2011.', 'b02':'Ajay produced more wheat in 2014.', 'b03':'Ajay produced 40 quintals in 2013.',
'b04':'Vijay produced 30 quintals in 2013.', 'b05':'Vijay produced 55 quintals in 2012.',
'b06':'Ajay produced 45 quintals in 2014.', 'b07':'Area = length × breadth, in square units.',
'b08':'The graph covers 2011–2014; it gives no value for 2025.',
'w01':'AB is 500 metres.', 'w02':'BC takes 11 minutes.', 'w03':'1500 metres.', 'w04':'25 minutes.',
'w05':'1000 metres.', 'w06':'Displacement is a vector quantity.', 'w07':'A copper strip.',
'w08':'Ranjit’s school telephone number is not given.'}
math_ids = {'m04','m05','m06','i01','i02','i03','i04','w03','w04'}
for old in json.loads((ROOT / 'evals/user_pdf_questions.json').read_text()):
    kind = 'visual' if old['kind'] in ('graph','diagram') else 'math' if old['id'] in math_ids else old['kind']
    refs = [(old['file'], old['page'], 'Darwin scientist box' if old['id']=='s06' else 'Previously exercised source fact; checked against original PDF')] if old['page'] else []
    add(old['id'], 'development', kind, old['file'], old['question'], old_expected[old['id']], refs,
        negative_reason=old_expected[old['id']] if kind == 'unanswerable' else None)

# Twenty additional development cases; previously exercised page/fact families
# remain on the development side rather than being reused as held-out tests.
add('d41','development','text',1,'How does dodder obtain nutrients from a host plant?',
    'Haustorial or sucking roots absorb nutrients from the host plant.',[(1,14,'Dodder paragraph')])
add('d42','development','text',1,'What does the first part of a binomial scientific name identify?',
    'The genus.',[(1,18,'Binomial nomenclature paragraph')])
add('d43','development','table',1,'What is the scientific name of hibiscus in the Living Things table?',
    'Hibiscus rosa-sinensis.',[(1,19,'Hibiscus row')])
add('d44','development','table',1,'What habitat is listed for lotus in the adaptation chart?',
    'Aquatic.',[(1,11,'Lotus row, Habitat column')])
add('d45','development','table',3,'In row i of Practice Set 26, what is the Base column value?',
    '3.',[(3,2,'Practice Set 26 row i, Base column')])
add('d46','development','table',3,'In row i of Practice Set 26, what is the Index column value?',
    '4.',[(3,2,'Practice Set 26 row i, Index column')])
add('d47','development','math',3,'What is the value of 2 raised to the eighth power in the repeated-multiplication example?',
    '256.',[(3,1,'Eight factors of 2')],reasoning='2×2×2×2×2×2×2×2 = 256; derived, not quoted result.')
add('d48','development','math',3,'According to the first-power rule, what is the value of 7 to the power 1?',
    '7.',[(3,1,'First power note')])
add('d49','development','math',4,'What is the HCF/GCD of 15, 45 and 105 in the worked example?',
    '15.',[(4,31,'Worked prime-factor example')])
add('d50','development','math',4,'What is the LCM of 15, 45 and 105 in the worked example?',
    '315.',[(4,31,'Worked prime-factor example')])
add('d51','development','visual',5,'Which animal is shown grazing in figure 7.1 Work?',
    'A cow.',[(5,1,'Figure 7.1, grazing animal')])
add('d52','development','multi_passage',1,'What common water-shedding adaptation is described for lotus leaves and duck feathers?',
    'A waxy covering makes water roll or flow off lotus leaves and duck feathers.',
    [(1,12,'Aquatic leaf surface discussion'),(1,15,'Duck and waterhen feathers')],
    facts=['Lotus leaves have a waxy surface that sheds water.','Water flows off waxy duck feathers.'])
add('d53','development','multi_passage',1,'Contrast how dodder obtains food with how frogs move and breathe in water.',
    'Dodder takes nutrients from its host through haustorial roots; frogs swim with webbed toes and breathe through skin in water.',
    [(1,14,'Dodder nutrition'),(1,15,'Frog swimming and respiration')],
    facts=['Dodder uses sucking roots to obtain host nutrients.','Frogs use webbed toes to swim.','Frogs breathe through skin in water.'])
add('d54','development','multi_passage',1,'Using the naming rule and the cow entry, identify the genus and species in Bos taurus.',
    'Bos is the genus and taurus is the species.',[(1,18,'First part genus, second species'),(1,19,'Cow scientific name')],
    facts=['Bos is genus.','taurus is species.'])
add('d55','development','multi_passage',3,'For the example 5 to the power 4, state its value and explain whether it is a square or a cube using the definitions.',
    'Its value is 625; exponent 4 is neither the second power (square) nor the third power (cube).',
    [(3,1,'5 to fourth example'),(3,2,'Square and cube definitions')],
    facts=['5^4 = 625.','Square means exponent 2 and cube means exponent 3.','The exponent-4 example is neither.'])
for id,doc,q,reason in [
('d56',1,'According to this science mini book, what is pi to 50 decimal places?','This science mini book supplies no 50-decimal expansion of pi.'),
('d57',1,'What classroom temperature was measured during the lotus adaptation activity?','No classroom temperature measurement is reported for that activity.'),
('d58',2,'What copper-strip thickness is specified for a lightning conductor in this mathematics mini book?','The scoped mathematics mini book does not specify a lightning conductor thickness.'),
('d59',3,'In what month and year did the depicted students receive their examination results?','The performance checker contains mathematical lessons/exercises, not dated examination results for students.'),
('d60',5,'What are the brand and model of Sachin and Sameer’s motorbike?','The exercise mentions a motorbike but identifies no brand or model.')]:
    add(id,'development','unanswerable',doc,q,reason,negative_reason=reason)

# Forty held-out cases; authoring/verification does not execute them against RAG.
for id,doc,page,q,a,region in [
('h01',1,13,'Why does the conical shape of snowy-region trees help them?','It prevents snow from accumulating on the tree.','Snowy-region plants'),
('h02',1,13,'What helps conifers withstand the extreme cold besides their conical shape?','Their thick bark.','Snowy-region plants'),
('h03',1,16,'What is the patagium that helps bats fly?','A thin fold of skin between the forelegs and hind legs.','Bats in aerial adaptations'),
('h04',1,16,'What property of bird bones helps make their bodies light for flight?','The bones are hollow.','Aerial adaptations'),
('h05',1,16,'How many stick-like legs are described for insects?','Six legs.','Insect aerial adaptations'),
('h06',5,6,'Which scientist named electric charges positive and negative?','Benjamin Franklin.','Electric charge names'),
('h07',5,8,'Who named the property electricity, and in what year according to the textbook?','Thomas Browne, in 1646 AD.','History callout'),
('h08',5,10,'What is the gold leaf electroscope used to detect?','Electric charge on an object.','Gold leaf electroscope')]:
    add(id,'held_out','text',doc,q,a,[(doc,page,region)])

for id,page,q,a,region in [
('h09',80,'In the passbook example, what is the balance after the 8 February 2016 transaction?','12000 rupees.','Passbook row 2, Balance'),
('h10',80,'How much was withdrawn by cheque 243965 on 12 February 2016?','3000 rupees.','Passbook row 3, Amount withdrawn'),
('h11',105,'According to Asmita’s cycling-time table, how many minutes did she take on Wednesday?','22 minutes.','Cycling table Wednesday'),
('h12',105,'According to Asmita’s cycling-time table, how many minutes did she take on Thursday?','18 minutes.','Cycling table Thursday'),
('h13',107,'In the school-distance frequency table, what is the frequency for score 4?','5.','Score 4 row'),
('h14',107,'What is the total frequency N in the school-distance example?','15.','Total frequency row'),
('h15',108,'In Priya’s pea-pod table, how many pods contained exactly 3 peas?','15 pods.','Peas=3 row'),
('h16',108,'In Priya’s pea-pod table, how many pods contained exactly 5 peas?','2 pods.','Peas=5 row')]:
    add(id,'held_out','table',4,q,a,[(4,page,region)])

for id,page,q,a,reason in [
('h17',74,'If 10 pens cost 60 rupees, what is the cost of 13 such pens in the example?','78 rupees.','60/10 × 13 = 78.'),
('h18',75,'If fifteen workers build the wall in eight hours, how long do twelve workers take?','10 hours.','15×8/12 = 10 hours.'),
('h19',76,'How is the 3500-rupee profit divided between Jhelum and Atharva?','Jhelum receives 1500 rupees; Atharva receives 2000 rupees.','Investment ratio 2100:2800 = 3:4; shares 3500×3/7 and 3500×4/7.'),
('h20',81,'What total amount does Neha return after one year on the 50000-rupee loan at 12 percent?','56000 rupees.','50000 + 50000×12/100 = 56000.'),
('h21',82,'What total amount does Sandeepbhau return on the 120000-rupee loan for four years at 8.5 percent simple interest?','160800 rupees.','120000 + 120000×8.5×4/100 = 160800.'),
('h22',94,'What is the area of the right-angled triangle with perpendicular sides 3.5 cm and 4.2 cm?','7.35 square centimetres.','0.5×3.5×4.2 = 7.35 cm².'),
('h23',100,'In Practice Set 48 figure i, find the hypotenuse x of the right triangle with legs 7 and 24.','25 units.','sqrt(7²+24²) = sqrt(625) = 25.')]:
    add(id,'held_out','math',4,q,a,[(4,page,'Named worked example or exercise figure')],reasoning=reason)

for id,doc,page,q,a,region in [
('h24',5,6,'In figure 8.1 A, do the two charged glass rods move toward or away from each other?','Away from each other: repulsion.','Figure 8.1 A arrows'),
('h25',5,9,'In figure 8.4, which way does the thin stream of water bend relative to the charged comb?','Toward the comb.','Comb and bent-water figure'),
('h26',4,73,'How many sectors are visible in circle C in the diameters illustration?','Six sectors.','Circle C'),
('h27',4,73,'How many sectors are visible in circle D in the diameters illustration?','Eight sectors.','Circle D'),
('h28',1,1,'Which instrument appears in the top-left picture on the General Science front cover?','A microscope.','Top-left cover image'),
('h29',4,116,'What are the three children doing around the rectangular tabletop on the mathematics back cover?','Painting the table/tabletop.','Back-cover central illustration')]:
    add(id,'held_out','visual',doc,q,a,[(doc,page,region)])

add('h30','held_out','multi_passage',4,'Using the notebooks table and the pens example, give notebooks per child and rupees per pen.',
    'Six notebooks per child and six rupees per pen.',[(4,73,'Children/notebooks ratios'),(4,74,'10 pens cost 60 rupees')],
    facts=['6 notebooks per child.','6 rupees per pen.'])
add('h31','held_out','multi_passage',4,'Explain why the wall-building example uses inverse proportion but partners’ profit shares follow their invested capital.',
    'For fixed wall work, more workers need fewer hours; partners receive profit in direct proportion to their investments.',
    [(4,75,'Workers and hours'),(4,76,'Partnership definition')],facts=['Workers and hours are inversely proportional.','Profit share is directly proportional to invested capital.'])
add('h32','held_out','multi_passage',5,'Compare static frictional charge in moist air with an induced charge after the nearby charged object is removed.',
    'Moist air absorbs static frictional charge; induced charge stays only while the charged object is nearby.',
    [(5,8,'Frictional electricity and moist air'),(5,9,'Induction duration callout')],
    facts=['Moist air absorbs static charge.','Induced charge does not persist when the nearby charged object is removed.'])
add('h33','held_out','multi_passage',4,'Using the frequency-table rules and Priya’s pea-pod data, give the total peas and average, explaining why the divisor is 50 rather than 7.',
    '206 peas; mean 206/50 = 4.12 peas per pod. Fifty is the number of pods/total frequency; seven is only the number of score categories.',
    [(4,107,'Total frequency definition'),(4,108,'Pea counts, frequencies and mean')],
    facts=['Weighted total 206 peas.','Mean 4.12 peas per pod.','Divide by total frequency 50, not seven categories.'])
add('h34','held_out','multi_passage',1,'Compare the cold-protection adaptations of snowy-region conifers and snowy-region animals.',
    'Conifers have thick bark; snowy-region animals have long thick hair. These protect against cold.',
    [(1,13,'Thick bark of conifers'),(1,16,'Long thick hair of snowy-region animals')],
    facts=['Conifers have thick bark.','Snowy-region animals have long thick hair.','These provide protection from cold.'])
add('h35','held_out','multi_passage',4,'What investment ratios determine the profit shares in the Jhelum/Atharva example and the Abdul/Sejal/Soham portion of the greeting-card example?',
    'Jhelum:Atharva is 3:4; Abdul:Sejal:Soham is 3:7:5.',[(4,76,'Investment ratio 2100:2800'),(4,77,'Greeting-card investors 30:70:50')],
    facts=['Jhelum:Atharva = 3:4.','Abdul:Sejal:Soham = 3:7:5.'])
for id,doc,q,reason in [
('h36',1,'What is the exact age in years of the deodar tree illustrated in figure 1.5?','No measured age of the depicted tree is stated.'),
('h37',4,'What is the full bank account number associated with the passbook example?','The passbook example lists transactions, not a full bank account number.'),
('h38',4,'What cultivar of peas did Priya’s mother buy?','No pea cultivar is identified.'),
('h39',5,'What exact day, month and year was Thales born?','The textbook gives an approximate historical period, not an exact birth date.'),
('h40',4,'What is the proper name of the Government School in the notebooks example?','The school is described generically and has no stated proper name.')]:
    add(id,'held_out','unanswerable',doc,q,reason,negative_reason=reason)


def main():
    if (HERE/'freeze.json').exists():
        raise RuntimeError('Dataset is frozen. Author a new version instead of overwriting it.')
    assert len(cases) == 100
    assert Counter(c['category'] for c in cases) == {'text':20,'table':20,'math':20,'visual':15,'multi_passage':10,'unanswerable':15}
    dev = [c for c in cases if c['split'] == 'development']
    held = [c for c in cases if c['split'] == 'held_out']
    assert len(dev) == 60 and len(held) == 40
    dev_groups = {e['page_cluster'] for c in dev for e in c['evidence']}
    held_groups = {e['page_cluster'] for c in held for e in c['evidence']}
    assert not dev_groups & held_groups, 'Source page family overlaps the split.'
    for name, subset in [('development.json',dev),('held_out.json',held)]:
        (HERE / name).write_text(json.dumps(subset,indent=2,ensure_ascii=False),encoding='utf-8')
    (HERE / 'split_manifest.json').write_text(json.dumps({'development_ids':[c['id'] for c in dev],
        'held_out_ids':[c['id'] for c in held], 'page_cluster_overlap': [],
        'development_clusters':sorted(dev_groups),'held_out_clusters':sorted(held_groups),
        'policy':'All prior 40 diagnostic questions remain development. Exact duplicate PDF pages are one cluster. No held-out RAG queries in Phase 1.'},indent=2))
    # Source render evidence, independent of the application extraction output.
    refs = sorted({(e['document'],e['page']) for c in cases for e in c['evidence']})
    (OUT / 'evidence_sheets').mkdir(exist_ok=True)
    for offset in range(0,len(refs),4):
        sheet = Image.new('RGB',(1660,2360),'#dddddd')
        for i,(document,number) in enumerate(refs[offset:offset+4]):
            with pymupdf.open(manifest[document-1]['source_path']) as pdf:
                pix = pdf[number-1].get_pixmap(dpi=110,alpha=False)
            img=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            img.thumbnail((820,1140))
            x,y=(i%2)*830,(i//2)*1180
            sheet.paste(img,(x,y+30));ImageDraw.Draw(sheet).text((x+5,y+7),f'PDF {document}, physical page {number}',fill='black')
        sheet.save(OUT/'evidence_sheets'/f'evidence_{offset//4+1:02}.jpg')
    print('Cases:',len(cases),'Development:',len(dev),'Held-out:',len(held),'Source pages:',len(refs))
    print('Categories:',dict(Counter(c['category'] for c in cases)))


if __name__ == '__main__':
    main()
