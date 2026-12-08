const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
class Element {
  constructor(tag='div') { this.tagName=tag; this.children=[]; this.textContent=''; this.innerHTML=''; this.value=''; this.disabled=false; this.attributes={}; this.style={}; }
  replaceChildren(...children) { this.children=children; }
  appendChild(child) { this.children.push(child); return child; }
  append(...children) { this.children.push(...children); }
  addEventListener() {}
  setAttribute(name,value) { this.attributes[name]=value; }
}
const elements = new Map();
const document = {getElementById(id) {if(!elements.has(id)) elements.set(id,new Element());return elements.get(id);}, createElement(tag) {return new Element(tag);}};
let requests=[];
let resolveRequest;
const context=vm.createContext({window:{},document,console,Date,Promise,Set,Number,String,Math,
  fetch:(url,options)=>{requests.push({url,options});return new Promise(resolve=>{resolveRequest=resolve;});},
  setInterval:()=>1,clearInterval:()=>{},setTimeout:()=>1,confirm:()=>true});
vm.runInContext(fs.readFileSync('frontend/app.js','utf8'),context);
vm.runInContext(`renderAnswer({status:'insufficient_context',answer:'Not provided',inference:{grounding_status:'not_semantically_verified'}})`,context);
assert.match(elements.get('answerBox').textContent,/Not enough supporting evidence/);
assert.doesNotMatch(elements.get('answerBox').textContent,/pending/);
vm.runInContext(`renderConfidence(null,{grounding_status:'model_checked'})`,context);
assert.match(elements.get('confidenceBox').textContent,/not a confidence score/);
vm.runInContext(`renderChunks({retrieved_chunks:[{text:'source',source:'book.pdf',page:1}],inference:{grounding_status:'model_checked',grounding:{claims:[{text:'cow',evidence:[{context_index:1,source:'book.pdf',page:1,image_sha256:'cow',url:'/v1/documents/abc/evidence/1/assets/page-1-region-4.png'}]}]},visual_evidence:[{url:'/v1/documents/abc/evidence/1/assets/page-1-region-1.png'},{url:'/v1/documents/abc/evidence/1/assets/page-1-region-4.png'}]}})`,context);
const cards=elements.get('resultsBox').children;
assert.match(cards[0].children[0].textContent,/Claim evidence/);
assert.equal(cards.at(-1).tagName,'details');
const images=cards.flatMap(c=>c.children).filter(c=>c.tagName==='img');
assert.equal(images.length,1);
assert.match(images[0].src,/region-4/);
(async()=>{
  const invalid=vm.runInContext("api('/v1/ask',{},1,1)",context);
  resolveRequest({ok:false,status:422,headers:{get:()=> 'application/json'},json:async()=>({detail:[{loc:['body','top_k_dense'],msg:'Input should be greater than or equal to 1'}]})});
  await assert.rejects(invalid,/Top results: Input should be greater than or equal to 1/);
  requests=[];
  elements.get('queryInput').value='What is the archive code?';
  const first=vm.runInContext('runSearch()',context);
  await vm.runInContext('runSearch()',context);
  assert.equal(requests.length,1,'Repeated Enter must not start another inference');
  assert.equal(elements.get('searchBtn').disabled,true);
  resolveRequest({ok:true,status:200,headers:{get:()=> 'application/json'},json:async()=>({answer:'CODE',status:'answered',inference:{grounding_status:'model_checked'},retrieved_chunks:[]})});
  await first;
  assert.equal(elements.get('searchBtn').disabled,false);
  assert.equal(elements.get('answerBox').attributes['aria-busy'],'false');
  console.log('PASS: abstention, evidence labeling/order, selected image and duplicate-submit recovery');
})().catch(error=>{console.error(error);process.exitCode=1;});
