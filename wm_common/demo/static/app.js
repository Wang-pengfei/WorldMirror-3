'use strict'
const $=id=>document.getElementById(id)
const icons={
  download:'M12 3v12m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  upload:'M12 16V3m-6 6 6-6 6 6M4 14v6h16v-6',
  film:'M3 5h13v14H3zM16 10l5-3v10l-5-3',
  folder:'M2 6q0-2 2-2h6l2 3h8q2 0 2 2v9q0 2-2 2H4q-2 0-2-2Z',
  box:'M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5M12 12v10',
  focus:'M9 3H3v6m12-6h6v6m0 6v6h-6m-6 0H3v-6M8 12h8m-4-4v8',
  top:'M3 12l9-9 9 9M12 4v13M4 17v4h16v-4',
  theme:'M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18Zm0 0v18m3-16v14m3-12v10',
  camera:'M3 7h4l2-3h6l2 3h4v13H3ZM16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  expand:'M9 3H3v6M15 3h6v6M3 15v6h6m6 0h6v-6',
  play:'M6 4l13 8-13 8Z',pause:'M8 4v16m8-16v16',
  panels:'M3 4h18v16H3zM3 12h18M9 12v8m6-8v8'
}
const icon=id=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[id]+'"/></svg>'
document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon))
const available=document.documentElement.dataset.scenes?.split(' ')
const wm=document.documentElement.dataset.model==='worldmirror3'
$('trajectory').defaultChecked=$('trajectory').checked=!wm
const examples=JSON.parse(document.documentElement.dataset.gallery||'null')??[
  ['I12','House Interior','indoor_home'],
  ['I03','Restaurant','indoor_restaurant'],
  ['D08','Thean Hou Temple','thean_hou_temple'],
  ['D09','Aerial City','aerial_day_city'],
  ['S01','Old Town','uzbekistan_oldtown_walk'],
  ['O02','Oxford Courtyard','oxford_courtyard']
].filter(([code])=>!available||available.includes(code))
$('thumbs').hidden=document.querySelector('.examples').hidden=!examples.length
const imageExample=()=>wm&&selected
let videoFps=2, galleryFps=1
let preferVisibility=wm, usualSky=true, sampleUrl, previewRequest, skyReady=true, visibilityReady=false, maskRequest
if(wm){
  $('modes').hidden=true
  $('hint').textContent='Overlapping windows for long sequences.'
}else{
  const hosted=document.documentElement.hasAttribute('data-hosted')
  $('maxFrames').max=hosted?'64':''
  $('maxFrames').value=hosted?'64':''
  $('maxFrames').placeholder='All'
}
function configureSampling(){
  const fps=$('sampleFps'), gallery=!!imageExample()
  fps.replaceChildren()
  fps.setAttribute('aria-label',gallery?'Example sampling rate':'Video sampling rate')
  for(let i=1;i<=(gallery?4:48);i++)fps.add(new Option((i/4)+' FPS',i/4))
  fps.value=gallery?galleryFps:videoFps
}
function imageCount(){
  return Math.min(frameLimit(),photos.length|| (imageExample()?Math.ceil(selected[2]*sampleRate()):0))
}
function frameLimit(){
  const field=$('maxFrames')
  return field.validity.valid&&field.valueAsNumber>0?field.valueAsNumber:Infinity
}
function sampleRate(){
  if(wm)return Number($('sampleFps').value)
  return !photos.length?Number($('sampleFps').value):8
}
function previewRate(){
  return selected?.[0]==='O02'?Math.min(8,sampleRate()):sampleRate()
}
let resultBase, videoFile
const sceneCount=examples.length+' scenes'
const source=$('source'), stage=$('stage'), slider=$('frame')
let mode=wm?'multi':'kv', selected=null, viewer, data, job, videoUrl, imageUrl, photos=[], frame=0, total=0, folderTimer, reading=0
const ttl=document.documentElement.hasAttribute('data-hosted')?15:60
$('expiry').textContent='Links expire after '+ttl+' min of inactivity.'
const defaultMessage=$('message').textContent
const status=s=>$('message').textContent=s
function empty(title,prompt){
  $('headline').textContent=title
  $('prompt').textContent=prompt
}
function fill(el){el.style.setProperty('--fill',100*(el.value-el.min)/(el.max-el.min)+'%')}
function edgeSteps(){return $('edgeFilter').checked?Math.round(2*Number($('threshold').value)):0}
function render(){
  $('edgeValue').value=$('threshold').value+'%'
  fill($('threshold'))
  $('threshold').disabled=!$('edgeFilter').checked
  const tooShort=data&&!job&&data.times.length<5
  $('skyFilter').disabled=!!job||!!maskRequest
  $('visibility').disabled=!!job||!!maskRequest||!!tooShort
  $('visibilityLabel').classList.toggle('short',!!tooShort)
  $('visibility').checked=preferVisibility&&!tooShort
  $('defaults').disabled=!!maskRequest
  $('pct').value=$('confidence').value+'%'
  $('px').value=Number($('size').value).toFixed(2).replace(/0$/,'')+' px'
  $('scaleValue').value=$('scale').value+'×'
  $('widthValue').value=$('wire').value+' px'
  for(const id of ['confidence','size','frame','scale','wire'])fill($(id))
  $('scale').disabled=!$('cameras').checked
  $('wire').disabled=!$('cameras').checked&&!$('trajectory').checked
  if(!data)return
  const sky=$('skyFilter').checked&&skyReady
  const visibility=$('visibility').checked&&visibilityReady
  const excluded=(sky?1:0)|(edgeSteps()<<1)|(visibility?128:0)
  $('exports').hidden=!!job||!!maskRequest
  if(resultBase&&!job){
    const options=new URLSearchParams({confidence:$('confidence').value,sky,edge_steps:edgeSteps(),visibility})
    for(const [id,file] of [['ply','pointcloud.ply'],['results','results.zip']]){
      $(id).href=resultBase.replace(/scene$/, 'files/'+file)+'?'+options
    }
  }
  const n=viewer.update(frame,$('display').value,+$('confidence').value,+$('size').value,$('trajectory').checked,
    $('cameras').checked,+$('scale').value,+$('wire').value,rgbFrame,excluded,$('distance').checked)
  $('metrics').textContent=n.toLocaleString('en-US')+' points'
  $('exportCount').textContent=data.ranges.at(-1).toLocaleString('en-US')+' points across all frames'
  if($('matrices').open){
    const matrix=m=>m.map(row=>row.map(v=>v.toFixed(4).padStart(9)).join(' ')).join('\n')
    $('params').textContent='View '+(frame+1)+' · K (px)\n'+matrix(data.K[frame])+
      '\n\nCamera to world · OpenCV\n'+matrix(data.poses[frame])
  }
}
const sheetSize=()=>data?.sheetSize??10
const sheets=new Map()
const panels=document.querySelectorAll('#strip canvas')
let rgbFrame=-1, stripFrame=-1
function resetSheets(){
  for(const item of sheets.values())item.controller.abort()
  sheets.clear()
  rgbFrame=stripFrame=-1
  for(const c of panels)c.getContext('2d').clearRect(0,0,c.width,c.height)
}
function requestSheet(index){
  if(index<0||index*sheetSize()>=total||sheets.has(index))return
  const item={controller:new AbortController()}
  sheets.set(index,item)
  const url=resultBase+'-'+index+'.jpg'
  fetch(url,{signal:item.controller.signal}).then(res=>{
    if(!res.ok)throw Error('Missing frame sheet')
    return res.blob()
  }).then(async blob=>{
    if(sheets.get(index)!==item)return
    const img=new Image()
    img.src=URL.createObjectURL(blob)
    try{await img.decode()}finally{URL.revokeObjectURL(img.src)}
    if(sheets.get(index)!==item)return
    item.image=img
    if(Math.floor(frame/sheetSize())===index){diagnostics();render()}
  }).catch(()=>{
    if(sheets.get(index)!==item)return
    sheets.delete(index)
    if(Math.floor(frame/sheetSize())===index)status('Frame preview unavailable. Seek to retry.')
  })
}
function diagnostics(){
  if(!data)return
  const index=Math.floor(frame/sheetSize())
  // Bound decoded memory to five sheets, including a previous sheet for scrubbing.
  for(const [key,item] of sheets){
    if(key<index-1||key>index+3){
      item.controller.abort()
      sheets.delete(key)
    }
  }
  requestSheet(index)
  requestSheet(index+1)
  requestSheet(index+2)
  if(source.playbackRate>1)requestSheet(index+3)
  const image=sheets.get(index)?.image
  $('strip').setAttribute('aria-busy',String(!image))
  if(!image)return
  // Never clear the previous set during a fetch. Commit the three panels together.
  for(let j=0;j<panels.length;j++){
    if(j===0?rgbFrame===frame:$('strip').hidden||stripFrame===frame)continue
    const c=panels[j], h=Math.round(320*data.wh[1]/data.wh[0])
    if(c.width!==320||c.height!==h){c.width=320;c.height=h}
    c.getContext('2d').drawImage(image,j*320,180*(frame%sheetSize()),320,180,0,0,320,h)
  }
  rgbFrame=frame
  if(!$('strip').hidden)stripFrame=frame
}
function updateFrame(i,seek=false){
  frame=Math.max(0,Math.min(total-1,i))
  slider.value=frame
  $('counter').value=(total?frame+1:0)+' / '+total
  if(imageExample()){
    const url=selected[0]+'-'+Math.floor(frame/sampleRate())+'.jpg'
    if($('still').getAttribute('src')!==url)$('still').src=url
  }else if(photos.length){
    if(imageUrl)URL.revokeObjectURL(imageUrl)
    imageUrl=URL.createObjectURL(photos[frame])
    $('still').src=imageUrl
  }else if(seek&&Number.isFinite(source.duration)){
    source.currentTime=data?.times[frame]??frame/previewRate()
  }
  diagnostics()
  render()
}
function timeline(n,current=0,seek=false){
  total=n
  slider.max=Math.max(1,n-1)
  slider.disabled=$('play').disabled=n<2
  updateFrame(current,seek)
}
function playIcon(){
  const playing=folderTimer||!source.paused
  $('play').innerHTML=icon(playing?'pause':'play')
  $('play').setAttribute('aria-label',playing?'Pause':'Play')
}
function stop(){
  source.pause()
  clearInterval(folderTimer)
  folderTimer=null
  playIcon()
}
function resultUI(ready){
  $('exports').hidden=!ready||!!job
  $('matrices').hidden=!ready
  if(ready&&!job)$('npz').href=resultBase.replace(/scene$/,'files/cameras.npz')
  stage.classList.toggle('loaded',ready)
  $('empty').hidden=ready
  $('metrics').hidden=!ready
  $('title').textContent=ready?(selected?.[1]||'Custom input')+' · '+(wm?'Multi-view':$(mode).textContent):'3D viewport'
  for(const id of ['top','home','snapshot','diagnostics','display'])$(id).disabled=!ready
  if(job&&ready)return
  $('load').classList.remove('busy')
  $('load').disabled=!(selected||photos.length||videoFile)
  $('load').querySelector('span').textContent=ready?'Run again':'Run reconstruction'
  if(ready)return
  $('strip').hidden=true
  $('diagnostics').setAttribute('aria-expanded','false')
}
function invalidate(){
  stop()
  job?.abort()
  maskRequest?.abort()
  maskRequest=null
  visibilityReady=false
  skyReady=true
  resetSheets()
  data=job=null
  resultBase=null
  $('maskNote').hidden=true
  $('visibilityLabel').classList.remove('short')
  $('visibility').checked=preferVisibility
  $('visibility').disabled=$('defaults').disabled=false
  $('threshold').disabled=!$('edgeFilter').checked
  for(const id of ['confidence','skyFilter','edgeFilter'])$(id).disabled=false
  $('sample').hidden=!videoFile
  previewRequest?.abort()
  if(sampleUrl)URL.revokeObjectURL(sampleUrl)
  $('samples').hidden=true
  follow=true
  $('progress').hidden=$('timing').hidden=true
  resetConfidence()
  viewer?.clear()
  resultUI(false)
  const active=selected||photos.length||videoFile
  empty(selected?.[1]||(active?'Local preview':'No scene loaded'),active?'Run reconstruction to explore the point cloud and camera path.':'Choose an example or add your own footage to begin.')
  $('sampling').hidden=!!photos.length
  if(imageExample()){
    status(imageCount()+' of '+selected[2]+' images · 1 FPS uses every image up to Max frames.')
    return
  }
  if(wm){status(active?'Filters apply to the viewer and both downloads.':defaultMessage);return}
  const size=$('resolution').value+' px long edge'
  status(photos.length?Math.min(photos.length,frameLimit())+' images · '+size:selected?size+' · Up to '+previewRate()+' FPS':active?'Sent to the server when you run.':defaultMessage)
}
function select(example=null,files=[]){
  reading++
  stop()
  source.preload=example?'auto':'metadata'
  source.removeAttribute('src')
  source.removeAttribute('poster')
  source.load()
  $('still').removeAttribute('src')
  for(const url of [imageUrl,videoUrl])if(url)URL.revokeObjectURL(url)
  imageUrl=videoUrl=videoFile=null
  photos=[]
  selected=example
  if(wm)configureSampling()
  const active=!!(example||files.length)
  $('drop').hidden=active
  $('clear').hidden=$('sourceName').hidden=!active
  $('hover').textContent=example?.[1]||sceneCount
  for(const btn of $('thumbs').children)btn.setAttribute('aria-pressed',btn.dataset.code===example?.[0])
  if(wm){
    $('skyFilter').checked=example?.[3]?false:usualSky
    $('hint').textContent=example?.[3]?'Aerial · Single pass, sky retained by default.':'Overlapping windows for long sequences.'
  }
  if(imageExample()){
    $('sourceName').textContent=example[1]+' · '+example[2]+' images'
  }else if(example){
    source.poster=example[0]+'.jpg'
    source.src=example[0]+'_'+example[2]+'.mp4'
    $('sourceName').textContent=example[1]
  }else if(files.length){
    if(files[0].type.startsWith('video/')||isVideo(files[0])){
      videoFile=files[0]
      videoUrl=URL.createObjectURL(videoFile)
      source.src=videoUrl
      $('sourceName').textContent=files[0].name
    }else{
      photos=files
      $('sourceName').textContent=files.length+' images · '+files[0].name+' … '+files.at(-1).name
    }
  }
  $('still').hidden=!(photos.length||imageExample())
  source.hidden=!(example&&!wm||videoUrl)
  invalidate()
  timeline(imageCount())
}
examples.forEach(example=>{
  const btn=document.createElement('button'),img=new Image()
  btn.title=img.alt=example[1]
  btn.dataset.code=example[0]
  img.src=example[0]+'.jpg'
  btn.append(img)
  btn.onclick=()=>select(example)
  btn.onmouseenter=()=>$('hover').textContent=example[1]
  btn.onmouseleave=()=>$('hover').textContent=selected?.[1]||sceneCount
  $('thumbs').append(btn)
})
const isVideo=f=>(/\.(mp4|mov|webm|gif|avi)$/i).test(f.name)
function local(files){
  const video=files.find(isVideo)
  const images=files.filter(f=>(/\.(png|jpe?g|webp|tiff?|bmp)$/i).test(f.name))
  const key=f=>f.webkitRelativePath||f.name
  images.sort((a,b)=>key(a).localeCompare(key(b),'en',{numeric:true}))
  if(video&&files.length>1)return status('Choose one video or a set of images.')
  if(video)select(null,[video])
  else if(images.length)select(null,images)
  else status('Choose a video or a folder of JPG or PNG images.')
}
for(const [button,input] of [['videoPick','videoFile'],['photoPick','photoFile'],['folderPick','folder']]){
  $(button).onclick=()=>$(input).click()
  $(input).onchange=e=>{local([...e.target.files]);e.target.value=''}
}
async function readEntry(entry){
  if(entry.isFile)return [await new Promise((ok,fail)=>entry.file(ok,fail))]
  const reader=entry.createReader(),files=[]
  for(;;){
    const entries=await new Promise((ok,fail)=>reader.readEntries(ok,fail))
    if(!entries.length)return files
    for(const item of entries)files.push(...await readEntry(item))
  }
}
const preview=$('preview')
preview.ondragover=e=>{e.preventDefault();preview.classList.add('over')}
preview.ondragleave=()=>preview.classList.remove('over')
preview.ondrop=async e=>{
  e.preventDefault()
  preview.classList.remove('over')
  const token=++reading
  try{
    const entries=[...e.dataTransfer.items].map(x=>x.webkitGetAsEntry?.()).filter(Boolean)
    const files=entries.length?(await Promise.all(entries.map(readEntry))).flat():[...e.dataTransfer.files]
    if(token===reading)local(files)
  }catch{status('Cannot read that folder. Try the file picker.')}
}
$('clear').onclick=()=>select()
for(const id of ['kv','vo'])$(id).onclick=()=>{
  if(mode===id)return
  mode=id
  for(const name of ['kv','vo'])$(name).setAttribute('aria-pressed',name===mode)
  $('hint').textContent=mode==='kv'?'Build the scene frame by frame.':'Align overlapping windows and check for loops.'
  invalidate()
}
$('sampleFps').onchange=()=>{
  if(imageExample())galleryFps=sampleRate()
  else if(wm)videoFps=sampleRate()
  invalidate()
  if(!source.hidden&&Number.isFinite(source.duration)){
    timeline(Math.min(frameLimit(),Math.ceil(source.duration*previewRate())))
    sync()
  }else if(photos.length||imageExample())timeline(imageCount())
}
const headers={'X-Studio':'1'}
let follow=true
async function requestResult(url,type,signal){
  for(let retry=0;;retry++){
    try{
      const res=await fetch(url,{signal,cache:'no-store'})
      if(!res.ok)throw Error('Result unavailable. Please retry.')
      return await res[type]()
    }catch(e){
      if(signal.aborted||retry>=2)throw e
      await new Promise(resolve=>setTimeout(resolve,250*(retry+1)))
    }
  }
}
async function loadScene(base,signal){
  const [meta,buffer]=await Promise.all([requestResult(base+'.json','json',signal),requestResult(base+'.bin','arrayBuffer',signal)])
  signal.throwIfAborted()
  if(buffer.byteLength!==(meta.pointFlags?17:16)*meta.offsets.at(-1))throw Error('Incomplete point cloud')
  const current=data?frame:0
  stop()
  resetSheets()
  viewer??=createViewer(stage)
  viewer.load(meta,buffer,selected?.[0]||'custom')
  resultBase=base
  data=meta
  if($('auto').getAttribute('aria-pressed')==='true')resetConfidence()
  timeline(meta.times.length,current,true)
}
function showBlock(buffer,base){
  const end=4+new DataView(buffer).getUint32(0,true)
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,end-4)))
  const n=meta.times.length
  if(meta.start!==(data?.times.length??0)||!n||n!==Math.min(meta.sheetSize,meta.total-meta.start)||
     meta.poses.length!==n||meta.K.length!==n||meta.offsets.length!==n+1)
    throw Error('Incomplete frame sequence')
  if(!data){
    viewer??=createViewer(stage)
    viewer.load(meta,buffer.slice(end),selected?.[0]||'custom')
    resultBase=base
    data=meta
    stop()
    resultUI(true)
  }else viewer.append(meta,buffer.slice(end))
  if($('auto').getAttribute('aria-pressed')==='true')resetConfidence()
  total=data.times.length
  slider.max=Math.max(1,total-1)
  slider.disabled=$('play').disabled=total<2
  updateFrame(follow?total-1:frame,follow)
}
const seconds=s=>s.toFixed(2)+' s'
function submitJob(body,signal){
  // XHR exposes actual upload completion independently of server response time.
  return new Promise((resolve,reject)=>{
    const xhr=new XMLHttpRequest()
    const cancel=()=>xhr.abort()
    xhr.open('POST','api/jobs')
    xhr.setRequestHeader('X-Studio','1')
    xhr.responseType='json'
    if(!selected){
      xhr.upload.onprogress=e=>{
        if(e.lengthComputable)status('Uploading · '+Math.round(100*e.loaded/e.total)+'%')
      }
    }
    xhr.onload=()=>{
      if(xhr.status===413)return reject(Error('The upload exceeds the server size limit.'))
      const reply=xhr.response
      if(xhr.status!==202||!reply?.id)
        return reject(Error(typeof reply?.detail==='string'?reply.detail:'Cannot submit this input.'))
      resolve(reply.id)
    }
    xhr.onerror=xhr.onabort=()=>reject(Error('Submission interrupted.'))
    xhr.onloadend=()=>signal.removeEventListener('abort',cancel)
    signal.addEventListener('abort',cancel,{once:true})
    xhr.send(body)
  })
}
async function runJob(signal,fresh){
  const body=new FormData()
  body.append('sample_fps',sampleRate())
  body.append('mode',mode)
  body.append('resolution',$('resolution').value)
  if($('maxFrames').value)body.append('max_frames',$('maxFrames').value)
  body.append('remove_sky',$('skyFilter').checked)
  if(wm){
  }
  if(fresh)body.append('fresh','true')
  if(selected)body.append('example',selected[0])
  else for(const file of videoFile?[videoFile]:photos)body.append('files',file)
  status(selected?'Submitting job…':'Uploading…')
  const id=await submitJob(body,signal)
  const path='api/jobs/'+id, base=path+'/scene'
  const cancel=()=>fetch(path,{method:'DELETE',headers,keepalive:true}).catch(()=>{})
  if(signal.aborted){cancel();signal.throwIfAborted()}
  signal.addEventListener('abort',cancel,{once:true})
  let next=0,fallback=false,delay=80
  for(;;){
    const state=await requestResult(path,'json',signal)
    signal.throwIfAborted()
    if(state.state==='failed'||state.state==='cancelled')throw Error(state.message)
    const progress=$('progress')
    progress.hidden=false
    if(state.total){
      progress.max=state.total
      progress.value=state.stage==='decode'||state.stage==='inference'?(state.decoded||0):state.done
    }else progress.removeAttribute('value')
    const speed=state.fps&&state.stage==='inference'?' · '+state.fps.toFixed(1)+' infer FPS · ~'+Math.ceil(state.eta_s)+' s':''
    status(state.message+speed)
    const title=state.stage==='model'?'Preparing model…':state.state==='queued'?'Queued':'Reconstructing…'
    empty(title,state.message+speed)
    while(!fallback&&next<state.blocks){
      try{
        // Fetch a backlog concurrently but keep frame order and memory bounded.
        const batch=Math.min(4,state.blocks-next)
        const blocks=await Promise.all(Array.from({length:batch},(_,i)=>
          requestResult(path+'/block-'+(next+i)+'.bin','arrayBuffer',signal)))
        signal.throwIfAborted()
        for(const block of blocks){
          showBlock(block,base)
          next++
        }
      }catch(e){
        signal.throwIfAborted()
        fallback=true
        console.warn('Using complete scene',e)
      }
    }
    if(state.state==='ready'){
      signal.removeEventListener('abort',cancel)
      const complete=!fallback&&data&&total===state.total
      if(complete)resultBase=base
      return {base,state,complete}
    }
    await new Promise(resolve=>setTimeout(resolve,delay))
    delay=Math.min(250,delay*2)
    signal.throwIfAborted()
  }
}
$('load').onclick=async()=>{
  if(job){invalidate();status('Cancelled');return}
  if(!selected&&!photos.length&&!videoFile)return
  if(!validNumber('maxFrames'))return
  const fresh=!!data,started=performance.now()
  invalidate()
  job=new AbortController()
  $('visibility').disabled=$('skyFilter').disabled=true
  const {signal}=job
  $('load').classList.add('busy')
  $('load').querySelector('span').textContent='Cancel'
  empty('Loading reconstruction…','Preparing the point cloud and camera path.')
  try{
    const {base,state,complete}=await runJob(signal,fresh)
    signal.throwIfAborted()
    if(!complete){
      status('Loading geometry…')
      await loadScene(base,signal)
      signal.throwIfAborted()
    }
    job=null
    skyReady=state.sky_ready!==false
    resultUI(true)
    render()
    $('progress').hidden=true
    const processing=state.processing_s??0
    const loading=Math.max(0,(performance.now()-started)/1000-processing-(state.queue_s??0))
    $('timing').textContent='Loading '+seconds(loading)+(state.cached?' · Saved result':' · Processing '+seconds(processing))
    $('timing').hidden=false
    const cpuSky=state.sky_backend?.includes('CPU')
    status(total+' frames · '+data.wh.join(' × ')+(cpuSky?' · Sky filter on CPU':''))
    updateMasks()
    if(innerWidth<=870)stage.scrollIntoView({behavior:'smooth'})
  }catch(e){
    if(signal.aborted)return
    invalidate()
    status(e.message)
  }
}
async function updateMasks(){
  if(!selected?.[3])usualSky=$('skyFilter').checked
  if(!data||job||maskRequest){render();return}
  const pending=[]
  if($('skyFilter').checked&&!skyReady)pending.push(['sky','skyFilter',1,'sky'])
  if(data.times.length>=5&&$('visibility').checked&&!visibilityReady)
    pending.push(['visibility','visibility',128,'multi-view'])
  if(!pending.length){render();return}
  maskRequest=new AbortController()
  const {signal}=maskRequest
  render()
  try{
    for(const [endpoint,id,bit,label] of pending){
      $('maskNote').hidden=false
      $('maskNote').textContent='Computing '+label+' filter…'
      try{
        const res=await fetch(resultBase.replace(/scene$/,endpoint),{method:'POST',headers,body:'',signal})
        if(!res.ok)throw Error()
        const mask=new Uint8Array(await res.arrayBuffer())
        signal.throwIfAborted()
        data.setMask(mask,bit)
        if(endpoint==='sky')skyReady=true
        else visibilityReady=true
      }catch{
        if(signal.aborted)return
        $(id).checked=false
        if(id==='visibility')preferVisibility=false
        status('Could not compute the '+label+' filter. Please retry.')
      }
    }
  }finally{
    if(!signal.aborted){maskRequest=null;$('maskNote').hidden=true;render()}
  }
}
$('skyFilter').oninput=updateMasks
$('visibility').oninput=()=>{
  preferVisibility=$('visibility').checked
  updateMasks()
}
window.addEventListener('pagehide',()=>job?.abort())
source.onloadedmetadata=()=>{
  if(data)source.currentTime=data.times[frame]
  else if(Number.isFinite(source.duration))timeline(Math.min(frameLimit(),Math.ceil(source.duration*previewRate())))
}
source.onerror=()=>{if(source.hasAttribute('src'))status('This browser cannot play the video format.')}
function sync(t=source.currentTime){
  if(source.hidden||!total)return
  let i=Math.round(previewRate()*t)
  if(data){
    const times=data.times
    if((job||total>=frameLimit())&&t>times.at(-1)){
      source.pause()
      source.currentTime=times.at(-1)
      return
    }
    i=times.findIndex(x=>x>=t)
    if(i<0)i=total-1
    else if(i>0&&t-times[i-1]<times[i]-t)i--
  }
  if(i!==frame)updateFrame(i)
}
// Use the timestamp of the video frame actually presented by the browser.
let callback
function cancelTick(){
  if(source.cancelVideoFrameCallback)source.cancelVideoFrameCallback(callback)
  else cancelAnimationFrame(callback)
}
function tick(){
  if(source.paused)return
  if(source.requestVideoFrameCallback){
    callback=source.requestVideoFrameCallback((_,info)=>{
      if(!source.seeking&&!source.paused)sync(info.mediaTime)
      tick()
    })
  }else{
    sync()
    callback=requestAnimationFrame(tick)
  }
}
source.onplay=()=>{follow=false;playIcon();cancelTick();tick()}
source.onpause=()=>{cancelTick();playIcon();if(!source.seeking)sync()}
source.onseeked=()=>sync()
$('play').onclick=()=>{
  follow=false
  if(folderTimer||!source.paused)return stop()
  if(frame===total-1)updateFrame(0,true)
  if(!photos.length&&!imageExample()&&!source.error)return source.play().catch(()=>status('Video playback unavailable.'))
  folderTimer=setInterval(()=>{
    if(frame===total-1)return stop()
    updateFrame(frame+1)
  },(wm?1000/sampleRate():125)/Number($('speed').value))
  playIcon()
}
$('speed').onchange=()=>{
  source.defaultPlaybackRate=source.playbackRate=Number($('speed').value)
  if(folderTimer){stop();$('play').click()}
}
slider.oninput=()=>{follow=false;stop();updateFrame(+slider.value,true)}
function resetConfidence(){
  $('confidence').value=data?.autoConfidence??$('confidence').defaultValue
  $('auto').disabled=!data
  $('auto').setAttribute('aria-pressed','true')
  $('pct').value=$('confidence').value+'%'
  fill($('confidence'))
}
$('auto').onclick=()=>{resetConfidence();render()}
$('confidence').oninput=()=>{$('auto').setAttribute('aria-pressed','false');render()}
for(const id of ['display','trajectory','cameras','size','scale','wire','threshold','edgeFilter'])$(id).oninput=render
$('defaults').onclick=()=>{
  resetConfidence()
  $('scale').value=$('scale').defaultValue
  $('wire').value=$('wire').defaultValue
  $('size').value=2
  $('trajectory').checked=$('trajectory').defaultChecked
  $('cameras').checked=true
  if(!job)$('skyFilter').checked=!selected?.[3]
  $('threshold').value=3
  $('edgeFilter').checked=true
  $('distance').checked=false
  if(!job)$('visibility').checked=preferVisibility=wm
  $('display').value='all'
  updateMasks()
}
$('bg').onclick=()=>stage.classList.toggle('dark')
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('work').requestFullscreen()
$('home').onclick=()=>viewer.fit()
$('top').onclick=()=>viewer.fit(true)
$('snapshot').onclick=()=>viewer.snapshot((selected?.[0]||'custom')+'-'+mode+'-'+frame)
$('diagnostics').onclick=()=>{
  $('strip').hidden=!$('strip').hidden
  $('diagnostics').setAttribute('aria-expanded',!$('strip').hidden)
  diagnostics()
}
function validNumber(id){
  $(id).required=wm||id!=='maxFrames'
  return $(id).reportValidity()
}
$('matrices').ontoggle=render
$('distance').onchange=render
$('maxFrames').onchange=$('sampleFps').onchange
$('resolution').onchange=invalidate
$('sample').onclick=async()=>{
  if(!validNumber('maxFrames'))return
  const form=new FormData()
  form.append('file',videoFile)
  previewRequest=new AbortController()
  const {signal}=previewRequest
  $('sample').disabled=true
  try{
    const res=await fetch('api/preview?fps='+sampleRate()+'&frames='+($('maxFrames').value||12),{method:'POST',body:form,headers,signal})
    if(!res.ok)throw Error()
    const blob=await res.blob()
    signal.throwIfAborted()
    if(sampleUrl)URL.revokeObjectURL(sampleUrl)
    $('samples').src=sampleUrl=URL.createObjectURL(blob)
    $('samples').hidden=false
  }catch{if(!signal.aborted)status('Preview unavailable. Try an MP4 video.')}
  finally{$('sample').disabled=false}
}
select()
