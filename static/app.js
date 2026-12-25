const $=id=>document.getElementById(id)
let rows=[], current=0, filter='All'
function node(tag,text,cls=''){
  const n=document.createElement(tag)
  n.className=cls
  n.textContent=text
  return n
}
function render(){
  $('filters').replaceChildren()
  $('queue').replaceChildren()
  const visible=r=>filter==='All'||r.status===filter
  if(!rows[current]||!visible(rows[current])) current=rows.findIndex(visible)
  for(const status of ['All','Draft','Conflict','Gap','Approved']){
    const count=rows.filter(r=>status==='All'||r.status===status).length
    const b=node('button',status+'  '+count,filter===status?'selected':'')
    b.onclick=()=>{filter=status;render()}
    $('filters').append(b)
  }
  $('progress').textContent=rows.filter(r=>r.status==='Approved').length+' / '+rows.length+' approved'
  rows.forEach((r,i)=>{
    if(!visible(r))return
    const b=node('button','','row '+(current===i?'selected':''))
    b.append(node('small',String(i+1).padStart(2,'0')),node('b',r.question),node('span',r.status,'pill '+r.status))
    b.onclick=()=>{current=i;render()}
    $('queue').append(b)
  })
  const d=$('detail'),r=rows[current]
  d.replaceChildren()
  if(!r){$('queue').append(node('p','No questions in this view.'));return}
  d.append(node('span',r.status,'pill '+r.status),node('h2',r.question))
  if(r.answer){
    const a=node('article','','answer')
    a.append(node('label','RESPONSE'),node('p',r.answer),node('small',r.reason))
    d.append(a)
    const approve=node('button',r.status==='Approved'?'Undo approval':'Approve response ✓','primary')
    approve.onclick=()=>{r.status=r.status==='Approved'?'Draft':'Approved';render()}
    d.append(approve,node('h3','Cited evidence'))
  }else d.append(node('p',r.reason+'. '+(r.status==='Gap'?'Request an updated policy.':'Ask the policy owner to resolve this before answering.')))
  function evidence(h){
    const a=node('article','')
    a.append(node('strong',h.source+' · p. '+h.page+' · §'+h.section),node('p',h.text),
      node('small','Cosine '+h.cosine+'  /  BM25 '+h.bm25+'  /  RRF '+h.rrf+'  /  Final '+h.score+'  /  ID '+h.fingerprint))
    return a
  }
  r.citations.forEach(i=>d.append(evidence(r.hits[i])))
  const trace=node('details','')
  trace.append(node('summary','Inspect retrieval · top '+r.hits.length),node('p','Rank fusion combines keyword and semantic search. Reranking uses cosine similarity, term coverage and fused rank. Scores are not probabilities.'))
  r.hits.forEach(h=>trace.append(evidence(h)))
  d.append(trace)
}
async function review(sample){
  const form=new FormData()
  $('error').textContent=''
  $('run').disabled=$('reset').disabled=$('new').disabled=true
  $('run').textContent='Reviewing…'
  try{
    if(sample){
      const data=await (await fetch('/demo')).json()
      form.append('demo','true')
      form.append('questions',data.questions.join('\n'))
    }else{
      if($('library').value)form.append('library_id',$('library').value)
      else{
        for(const file of $('files').files)form.append('files',file)
        form.append('dates',JSON.stringify([...$('expiry').querySelectorAll('input')].map(e=>e.value)))
        if($('saveAs').value.trim())form.append('save_as',$('saveAs').value.trim())
      }
      form.append('questions',$('qs').value)
    }
    const res=await fetch('/review',{method:'POST',body:form,headers:form.has('save_as')?{'X-ProofDesk':'save'}:{}})
    if(res.status>=500)throw Error('Inference failed. Check the model files and server log.')
    const data=await res.json()
    if(!res.ok)throw Error(data.detail)
    rows=data.rows;current=0;filter='All'
    $('title').textContent=sample?'Northstar AI':form.get('save_as')||(data.library_id?$('library').selectedOptions[0].textContent:'Document review')
    $('saveAs').value=''
    $('meta').textContent=(sample?'Fictional sample  ·  ':'')+data.count+' passages indexed'+(data.excluded.length?'  ·  Expired and excluded — '+data.excluded.join(', '):'')
    $('export').disabled=false
    $('setup').close()
    render()
  }catch(e){$($('setup').open?'error':'meta').textContent=e.message}
  finally{$('run').disabled=$('reset').disabled=$('new').disabled=false;$('run').textContent='Run review →'}
}
function switchSource(){
  const saved=!!$('library').value
  $('upload').hidden=saved
  $('files').required=!saved
  $('remove').hidden=!saved
}
$('library').onchange=switchSource
async function refreshLibraries(){
  $('library').replaceChildren(new Option('Upload documents',''))
  switchSource()
  $('storage').textContent='Checking saved libraries…'
  try{
    const res=await fetch('/libraries')
    if(!res.ok)throw Error()
    const data=await res.json()
    for(const item of data.libraries)$('library').add(new Option(item.name,item.id))
    $('storage').textContent=data.libraries.length+' saved · '+data.backend
    $('saveAs').disabled=false
  }catch{
    $('storage').textContent='Saved libraries unavailable. One-time uploads still work.'
    $('saveAs').disabled=true
    $('saveAs').value=''
  }
}
$('new').onclick=()=>{
  $('error').textContent=''
  $('setup').showModal()
  refreshLibraries()
}
$('remove').onclick=async()=>{
  const id=$('library').value
  if(!id||!confirm('Delete this library and its stored vectors? Any open review will remain visible until you refresh.'))return
  try{
    const res=await fetch('/libraries/'+id,{method:'DELETE'})
    if(!res.ok)throw Error()
    await refreshLibraries()
  }catch{$('error').textContent='Could not delete library.'}
}
$('close').onclick=()=>$('setup').close()
$('reset').onclick=()=>review(true)
$('form').onsubmit=e=>{e.preventDefault();review(false)}
$('files').onchange=()=>{
  $('expiry').replaceChildren()
  for(const file of $('files').files){
    const l=node('label',file.name+' · valid through (optional)')
    const input=node('input','');input.type='date';l.append(input);$('expiry').append(l)
  }
}
$('csv').onchange=async()=>{
  if(!$('csv').files.length)return
  const lines=(await $('csv').files[0].text()).trim().split(/\r?\n/)
  if(lines.shift().trim().toLowerCase()!=='question'){$('error').textContent='Expected a question header.';return}
  $('qs').value=lines.map(s=>s.replace(/^"(.*)"$/,'$1').replaceAll('""','"')).join('\n')
  $('error').textContent=''
}
$('export').onclick=()=>{
  const cell=v=>'"'+(/^\s*[=+@\-\t\r]/.test(v)?"'":"")+v.replaceAll('"','""')+'"'
  const table=[['Question','Status','Approved response','Evidence','Reason'],...rows.map(r=>[r.question,r.status,r.status==='Approved'?r.answer:'',
    r.citations.map(i=>{const h=r.hits[i];return h.source+' p.'+h.page+' §'+h.section+' #'+h.fingerprint}).join(' | '),r.reason])]
  const url=URL.createObjectURL(new Blob(['\ufeff'+table.map(row=>row.map(cell).join(',')).join('\r\n')],{type:'text/csv'}))
  const a=node('a','');a.href=url;a.download='proofdesk-review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
review(true)
