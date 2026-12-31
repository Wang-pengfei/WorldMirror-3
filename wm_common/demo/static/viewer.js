// The preview buffer stores XYZ float32, RGB uint8, per-frame confidence rank, then optional sky/edge flags.
function createViewer(stage) {
  const T = THREE, V = T.Vector3
  const canvas=document.createElement('canvas')
  const renderer=canvas.getContext('webgl2',{antialias:true,alpha:true,preserveDrawingBuffer:true})
    ?new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:true})
    :canvasRenderer(canvas)
  renderer.setPixelRatio(Math.min(2,devicePixelRatio))
  stage.append(renderer.domElement)
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(45,1,.001,1000)
  camera.up.set(0,-1,0)
  const controls = new T.OrbitControls(camera,renderer.domElement)
  const draw = () => renderer.render(scene,camera)
  controls.addEventListener('change', draw)
  new ResizeObserver(()=>{
    renderer.setSize(stage.clientWidth,stage.clientHeight,false)
    camera.aspect=stage.clientWidth/stage.clientHeight
    camera.updateProjectionMatrix()
    draw()
  }).observe(stage)
  let data, cloud, trail, frusta, active, image, indices, count, limit, radius
  let conf,flags,manual
  controls.addEventListener('start',()=>{manual=true})
  function clear(){
    manual=false
    conf=flags=null
    for(const item of [...scene.children]){
      scene.remove(item)
      item.geometry.dispose()
      item.material.map?.dispose()
      item.material.dispose()
    }
    data=cloud=trail=frusta=active=image=indices=null
    draw()
  }
  // Estimate depth along each source camera's optical axis. A far tail alone
  // is not enough: it must also disappear when low-confidence points are removed.
  function sceneDefaults(xyz,conf){
    const sample=[], depths=[]
    for(let i=0;i<data.poses.length;i++){
      const m=data.poses[i], end=data.offsets[i+1]
      const stride=Math.max(1,Math.ceil((end-data.offsets[i])/180))
      for(let j=data.offsets[i];j<end;j+=stride){
        if(flags[j]&3)continue
        const x=xyz[3*j],y=xyz[3*j+1],z=xyz[3*j+2]
        const depth=(x-m[0][3])*m[0][2]+(y-m[1][3])*m[1][2]+(z-m[2][3])*m[2][2]
        if(!Number.isFinite(depth)||depth<=0)continue
        sample.push({x,y,z,depth,rank:conf[j]})
        depths.push(depth)
      }
    }
    depths.sort((a,b)=>a-b)
    const quantile=(arr,q)=>arr[Math.floor((arr.length-1)*q)]
    const median=quantile(depths,.5)
    const far=4*median
    let threshold=20
    if(depths.length>=500&&quantile(depths,.9)>4.5*median){
      for(let cutoff=20;cutoff<=60;cutoff+=5){
        let kept=0,distant=0
        for(const p of sample){
          if(p.rank<cutoff*2.55)continue
          kept++
          if(p.depth>far)distant++
        }
        if(!kept||cutoff===20&&distant/kept<.05)break
        if(distant/kept<=.0005){threshold=cutoff;break}
      }
    }
    // Fit to the recommended subset so a few distant points cannot shrink
    // the foreground. Keep these bounds stable during playback and slider edits.
    const kept=sample.filter(p=>p.rank>=threshold*2.55)
    if(kept.length>=100){
      const axes=['x','y','z'].map(k=>kept.map(p=>p[k]).sort((a,b)=>a-b))
      data.bounds=[.01,.99].map(q=>axes.map(axis=>quantile(axis,q)))
    }
    if(!data.bounds){
      const center=data.poses[0].slice(0,3).map(row=>row[3])
      data.bounds=[-1,1].map(sign=>center.map(x=>x+sign))
    }
    data.autoConfidence=threshold
  }
  function fit(top=false){
    if(!data)return
    const box=new T.Box3(...data.bounds.map(p=>new V(...p)))
    for(const p of data.centers)box.expandByPoint(p)
    if(!manual)box.getCenter(controls.target)
    radius=Math.max(.0001,box.getSize(new V()).length()/2)
    if(manual)return
    // A three-quarter side view exposes the length of forward-moving sequences.
    const overview={S01:[-1,-.85,-1.35], D08:[.25,-.6,-1], O02:[.4,-1,-.46]}
    const direction=top?new V(0,-1,.0001):new V(...(overview[data.code]??[1,-.75,-1.05]))
    camera.position.copy(controls.target).addScaledVector(direction.normalize(),radius*(data.code==='S01'?1.93:2.32)/Math.min(camera.aspect,1))
    controls.update()
    draw()
  }
  // Same screen-space ribbons as the review viewer. WebGL native lines often cap at 1 px.
  function outline(segments,color,order){
    const geometry=new T.BufferGeometry()
    const corners=[]
    for(let i=0;i<segments;i++)corners.push(0,-1,1,-1,1,1,0,-1,1,1,0,1)
    geometry.setAttribute('corner',new T.Float32BufferAttribute(corners,2))
    for(const key of ['position','segmentEnd']){
      geometry.setAttribute(key,new T.BufferAttribute(new Float32Array(segments*6*3),3))
    }
    const material=new T.ShaderMaterial({
      transparent:true,depthTest:false,depthWrite:false,
      uniforms:{lineColor:{value:new T.Color(color)},resolution:{value:new T.Vector2()},
                lineWidth:{value:2},nearPlane:{value:camera.near}},
      vertexShader:`
    attribute vec3 segmentEnd;
    attribute vec2 corner;
    uniform vec2 resolution;
    uniform float lineWidth;
    uniform float nearPlane;
    varying vec2 pixelPosition;
    varying float segmentLength;
    void main(){
      vec4 a=modelViewMatrix*vec4(position,1.0),b=modelViewMatrix*vec4(segmentEnd,1.0);
      float nearZ=-max(nearPlane,0.000001);
      if(a.z>nearZ&&b.z>nearZ){gl_Position=vec4(2.0,2.0,2.0,1.0);pixelPosition=vec2(0.0);segmentLength=0.0;return;}
      if(a.z>nearZ)a=mix(a,b,(nearZ-a.z)/(b.z-a.z));
      if(b.z>nearZ)b=mix(b,a,(nearZ-b.z)/(a.z-b.z));
      vec4 ca=projectionMatrix*a,cb=projectionMatrix*b;
      vec3 na=ca.xyz/ca.w,nb=cb.xyz/cb.w;
      vec2 delta=(nb.xy-na.xy)*resolution*0.5;
      segmentLength=length(delta);
      vec2 direction=delta/max(segmentLength,0.000001),normal=vec2(-direction.y,direction.x);
      float halfWidth=lineWidth*0.5;
      vec3 ndc=mix(na,nb,corner.x);
      ndc.xy+=(normal*corner.y+direction*(2.0*corner.x-1.0))*lineWidth/resolution;
      pixelPosition=vec2(mix(-halfWidth,segmentLength+halfWidth,corner.x),corner.y*halfWidth);
      gl_Position=vec4(ndc,1.0);
    }`,fragmentShader:`
    uniform vec3 lineColor;
    uniform float lineWidth;
    varying vec2 pixelPosition;
    varying float segmentLength;
    void main(){
      float cap=max(max(-pixelPosition.x,pixelPosition.x-segmentLength),0.0);
      float distanceFromLine=length(vec2(cap,pixelPosition.y)),halfWidth=lineWidth*0.5;
      if(distanceFromLine>halfWidth)discard;
      float coverage=1.0-smoothstep(max(0.0,halfWidth-0.75),halfWidth,distanceFromLine);
      gl_FragColor=vec4(lineColor,coverage);
    }`});
    const mesh=new T.Mesh(geometry,material)
    mesh.frustumCulled=false
    mesh.renderOrder=order
    mesh.onBeforeRender=()=>renderer.getDrawingBufferSize(material.uniforms.resolution.value)
    scene.add(mesh)
    return mesh
  }
  function segment(mesh,index,a,b){
    const {position,segmentEnd}=mesh.geometry.attributes
    for(let k=0;k<6;k++){
      position.setXYZ(index*6+k,a.x,a.y,a.z)
      segmentEnd.setXYZ(index*6+k,b.x,b.y,b.z)
    }
    position.needsUpdate=segmentEnd.needsUpdate=true
  }
  function writeOutline(mesh,index,i,points){
    points.forEach((p,j)=>{
      segment(mesh,index*8+j*2,data.centers[i],p)
      segment(mesh,index*8+j*2+1,p,points[(j+1)%4])
    })
  }
  function imagePlane(){
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.BufferAttribute(new Float32Array(12),3))
    g.setAttribute('uv',new T.Float32BufferAttribute([0,1,1,1,1,0,0,0],2))
    g.setIndex([0,1,2,0,2,3])
    const canvas=document.querySelector('#strip canvas')
    canvas.width=320
    canvas.height=Math.round(320*data.wh[1]/data.wh[0])
    const texture=new T.CanvasTexture(canvas)
    texture.generateMipmaps=false
    texture.minFilter=T.LinearFilter
    const plane=new T.Mesh(g,new T.MeshBasicMaterial({
      side:T.DoubleSide,transparent:true,depthWrite:false,depthTest:false,map:texture
    }))
    plane.frustumCulled=false
    plane.renderOrder=3
    scene.add(plane)
    return plane
  }
  function corners(i,scale){
    const M=data.poses[i],K=data.K[i], [w,h]=data.wh
    const depth=data.faceWidth*scale*K[0][0]/w
    const at=(x,y)=>new V(...M.slice(0,3).map(r=>r[3]+depth*(r[2]+r[0]*(x-K[0][2])/K[0][0]+r[1]*(y-K[1][2])/K[1][1])))
    return [at(0,0),at(w,0),at(w,h),at(0,h)]
  }
  const distanceMode={value:false}, extent={value:1}
  function pointLayer(geometry){
    const material=new T.PointsMaterial({sizeAttenuation:false,vertexColors:true})
    material.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,{distanceMode,extent})
      shader.vertexShader='uniform bool distanceMode; uniform float extent;\n'+shader.vertexShader.replace(
        '#include <project_vertex>', `#include <project_vertex>
          if(distanceMode){
            float d=clamp(length(mvPosition.xyz)/extent-0.6,0.,1.);
            vColor.rgb=mix(vec3(.09,.38,.94),vec3(1.,.58,.09),d);
          }`)
    }
    const layer=new T.Points(geometry,material)
    layer.frustumCulled=false
    scene.add(layer)
    return layer
  }
  function load(meta,buffer,code){
    clear()
    data=meta
    data.code=code
    count=data.offsets.at(-1)
    if(buffer.byteLength!==(meta.pointFlags?17:16)*count)throw Error('Incomplete point cloud')
    const capacity=data.capacity??count, frames=data.total??data.poses.length
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.BufferAttribute(new Float32Array(3*capacity),3))
    g.setAttribute('color',new T.BufferAttribute(new Uint8Array(3*capacity),3,true))
    conf=new Uint8Array(capacity)
    flags=new Uint8Array(capacity)
    indices=new Uint32Array(capacity)
    g.setIndex(new T.BufferAttribute(indices,1))
    cloud=pointLayer(g)
    trail=outline(frames-1,0x1676fe,1)
    frusta=outline(8*frames,0x5faae6,2)
    active=outline(8,0xffc341,4)
    image=imagePlane()
    data.centers=[]
    data.length=0
    insert(buffer,0)
  }
  function append(meta,buffer){
    const n=data.times.length
    if(meta.start!==n||meta.total!==data.total||meta.offsets[0]!==count||
       meta.pointFlags!==data.pointFlags||meta.offsets.at(-1)>conf.length||
       buffer.byteLength!==(meta.pointFlags?17:16)*(meta.offsets.at(-1)-count))
      throw Error('Out-of-order scene block')
    for(const key of ['times','poses','K'])data[key].push(...meta[key])
    data.offsets.push(...meta.offsets.slice(1))
    insert(buffer,count)
  }
  function insert(buffer,offset){
    count=data.offsets.at(-1)
    const g=cloud.geometry, n=count-offset
    const {position,color}=g.attributes
    position.array.set(new Float32Array(buffer,0,3*n),3*offset)
    color.array.set(new Uint8Array(buffer,12*n,3*n),3*offset)
    conf.set(new Uint8Array(buffer,15*n,n),offset)
    if(data.pointFlags)flags.set(new Uint8Array(buffer,16*n,n),offset)
    for(const attr of [position,color]){
      attr.addUpdateRange?.(3*offset,3*n)
      attr.needsUpdate=true
    }
    for(let i=data.centers.length;i<data.poses.length;i++){
      const m=data.poses[i], b=new V(m[0][3],m[1][3],m[2][3])
      data.centers.push(b)
      if(i){
        const a=data.centers[i-1]
        data.length+=a.distanceTo(b)
        segment(trail,i-1,a,b)
      }
    }
    const length=data.length
    if(!offset||data.poses.length===data.total||data.poses.length>=2*data.fitted){
      sceneDefaults(position.array,conf)
      data.fitted=data.poses.length
    }
    fit()
    data.scale=null
    // Scale by path length, clamped to 4–6% of the robust scene diagonal.
    // Use one physical image width for all frames, even if focal length varies.
    data.faceWidth=T.MathUtils.clamp(length/9,radius*.08,radius*.12)
    // Space the reference cameras by translation, avoiding piles at slow turns.
    data.referenceFrames=[0]
    const spacing=Math.max(data.faceWidth*.92,length/24)
    data.centers.forEach((point,i)=>{
      if(point.distanceTo(data.centers[data.referenceFrames.at(-1)])>=spacing)data.referenceFrames.push(i)
    })
    if(!offset)limit=-1
    // Append only new frame ranges unless the user or auto filter changed.
    data.setMask=(mask,bit)=>{
      if(mask.length!==count)throw Error('Incomplete filter mask')
      for(let i=0;i<count;i++)flags[i]=(flags[i]&~bit)|(mask[i]?bit:0)
      limit=-1
    }
    data.filter=(value,excluded)=>{
      const key=value*256+excluded
      const edge=(excluded>>1)&31,hidden=excluded&129
      if(key!==limit)data.ranges=[0]
      if(data.ranges.length===data.offsets.length)return
      const start=data.ranges.at(-1)
      let k=start
      const threshold=value*2.55
      for(let j=data.ranges.length;j<data.offsets.length;j++){
        for(let i=data.offsets[j-1];i<data.offsets[j];i++){
          if(conf[i]>=threshold&&!(flags[i]&hidden)&&(!edge||((flags[i]>>2)&31)<=edge))indices[k++]=i
        }
        data.ranges.push(k)
      }
      if(k>start){
        g.index.addUpdateRange?.(start,k-start)
        g.index.needsUpdate=true
      }
      limit=key
    }
  }
  function update(i,mode,confidence,size,path,cams,scale,width,rgbFrame,excluded=0,distance=false){
    if(!data)return
    renderer.distance=distance
    renderer.extent=radius*2
    distanceMode.value=distance
    extent.value=radius*2
    data.filter(confidence,excluded)
    const ranges=data.ranges
    const start=mode==='one'?ranges[i]:0
    const end=mode==='all'?ranges.at(-1):ranges[i+1]
    cloud.geometry.setDrawRange(start,end-start)
    cloud.material.size=size
    trail.visible=path
    trail.geometry.setDrawRange(0,mode==='all'?6*(data.centers.length-1):6*i)
    frusta.visible=cams&&mode!=='one'
    frusta.geometry.setDrawRange(0,mode==='all'?48*data.referenceFrames.length:48*data.referenceFrames.filter(j=>j<=i).length)
    active.visible=cams
    if(data.scale!==scale){
      data.referenceFrames.forEach((j,k)=>writeOutline(frusta,k,j,corners(j,scale)))
    }
    if(data.scale!==scale||data.index!==i){
      const pts=corners(i,scale)
      writeOutline(active,0,i,pts)
      image.geometry.attributes.position.array.set(pts.flatMap(p=>p.toArray()))
      image.geometry.attributes.position.needsUpdate=true
      data.scale=scale
      data.index=i
    }
    for(const mesh of [trail,frusta,active])mesh.material.uniforms.lineWidth.value=width*renderer.getPixelRatio()
    image.visible=cams&&rgbFrame===i
    if(image.visible&&image.userData.frame!==i){
      image.material.map.needsUpdate=true
      image.userData.frame=i
    }
    draw()
    return end-start
  }
  function snapshot(name){
    const a=document.createElement('a')
    const canvas=document.createElement('canvas'), source=renderer.domElement
    canvas.width=source.width
    canvas.height=source.height
    const ctx=canvas.getContext('2d')
    ctx.fillStyle=getComputedStyle(stage).backgroundColor
    ctx.fillRect(0,0,canvas.width,canvas.height)
    ctx.drawImage(source,0,0)
    a.href=canvas.toDataURL()
    a.download=name+'.png'
    a.click()
  }
  return {load,append,clear,update,fit(top){manual=false;fit(top);manual=true},snapshot}
}

// Keep orbit, zoom, timeline and downloads usable on machines without WebGL2.
function canvasRenderer(canvas){
  const ctx=canvas.getContext('2d'),v=new THREE.Vector3()
  document.getElementById('tips').textContent='Sampled preview · WebGL2 unavailable'
  return {
    domElement:canvas,setPixelRatio(){},getPixelRatio(){return 1},
    setSize(w,h){canvas.width=w;canvas.height=h},
    render(scene,camera){
      const w=canvas.width,h=canvas.height
      ctx.clearRect(0,0,w,h)
      camera.updateMatrixWorld()
      for(const layer of scene.children){
        if(!layer.visible)continue
        const {attributes,index,drawRange}=layer.geometry
        if(attributes.segmentEnd){
          const {lineColor,lineWidth}=layer.material.uniforms
          ctx.strokeStyle=lineColor.value.getStyle()
          ctx.lineWidth=lineWidth.value
          ctx.beginPath()
          for(let j=0;j<Math.min(drawRange.count,attributes.position.count);j+=6){
            v.fromBufferAttribute(attributes.position,j).project(camera)
            if(Math.abs(v.z)>1)continue
            ctx.moveTo((v.x+1)*w/2,(1-v.y)*h/2)
            v.fromBufferAttribute(attributes.segmentEnd,j).project(camera)
            if(Math.abs(v.z)<=1)ctx.lineTo((v.x+1)*w/2,(1-v.y)*h/2)
          }
          ctx.stroke()
          continue
        }
        if(!layer.isPoints)continue
        const n=Math.min(drawRange.count,attributes.position.count)
        const step=Math.max(1,Math.ceil(n/30000)),size=layer.material.size
        const colors=attributes.color.array
        for(let j=0;j<n;j+=step){
          const k=index?index.array[drawRange.start+j]:j
          v.fromBufferAttribute(attributes.position,k)
          const t=this.distance?Math.min(1,Math.max(0,v.distanceTo(camera.position)/this.extent-.6)):0
          v.project(camera)
          if(Math.abs(v.z)>1)continue
          ctx.fillStyle=this.distance?'rgb('+(23+232*t)+','+(97+51*t)+','+(240-217*t)+')':
            'rgb('+colors[3*k]+','+colors[3*k+1]+','+colors[3*k+2]+')'
          ctx.fillRect((v.x+1)*w/2,(1-v.y)*h/2,size,size)
        }
      }
    }
  }
}
