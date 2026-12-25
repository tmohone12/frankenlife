// Header, field bins, then linked rows in stable order. Index zero ends a bin.
@group(0) @binding(0) var<storage,read> data:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> pixels:array<u32>;

fn hsv(h:f32,s:f32,v:f32)->vec3f {
    let p=abs(fract(h+vec3f(0,2.0/3.0,1.0/3.0))*6.0-3.0);
    return mix(vec3f(1),clamp(p-1.0,vec3f(0),vec3f(1)),s)*v;
}
fn colour(i:u32)->vec3f {
    let e=data[i].z;
    let v=data[i+1u];
    if(data[2].x==8.0){
        return hsv(v.x,0.72,0.28+0.72*e/(e+data[2].w));
    }
    let state=data[i+2u];
    let gene=data[i+3u];
    let mode=data[2].y;
    if(mode==2.0){
        let base=mix(vec3f(0.10,0.72,0.78),vec3f(0.95,0.76,0.20),saturate(v.z*1.15));
        return mix(base,vec3f(0.96,0.18,0.34),saturate(v.w*1.4));
    }
    if(mode==3.0){
        let h=0.5+0.5*cos(atan2(v.y,v.x)+vec3f(0,2.094,4.188));
        return mix(vec3f(0.18,0.24,0.36),h,saturate(length(v.xy)*0.22));
    }
    var hue=atan2(gene.y,gene.x)/6.2831853+0.18*gene.z;
    var sat=clamp(0.80+0.16*gene.w,0.62,0.98);
    var lift=1.0;
    if(mode==0.0){
        hue+=0.20*(0.55*state.x-0.45*state.y)+0.08*state.z;
        sat=clamp(0.76+0.20*state.w,0.56,0.98);
        lift=0.72+0.42*saturate(0.5+0.5*state.z);
    }
    return saturate(hsv(hue,sat,(0.64+0.36*tanh(e*0.25))*lift));
}
fn index(cell:vec2i,grid:vec2i)->u32 {
    var p=((cell%grid)+grid)%grid;
    if(data[2].z!=0.0){p.y=clamp(cell.y,0,grid.y-1);}
    return 4u+u32(p.y*grid.x+p.x);
}
fn field(pos:vec2f,grid:vec2i,offset:u32)->vec4f {
    let b=vec2i(floor(pos));
    let t=fract(pos);
    return mix(mix(data[index(b,grid)+offset],data[index(b+vec2i(1,0),grid)+offset],t.x),
               mix(data[index(b+vec2i(0,1),grid)+offset],data[index(b+1,grid)+offset],t.x),t.y);
}
fn shade(pixel:vec2f)->vec3f {
    let extent=data[0].zw;
    let scale=data[1].z;
    let delta=(pixel-data[0].xy*0.5)/scale;
    let pos=data[1].xy+delta;
    let style=data[2].x;
    let clamp_y=data[2].z!=0.0;
    let exposure=data[3].z;
    let grid=vec2i(data[3].xy);
    let black=vec3f(0);
    if(style!=8.0 && (abs(delta.x)>extent.x*0.5 ||
       select(abs(delta.y)>extent.y*0.5,pos.y<0.0 || pos.y>=extent.y,clamp_y))){return black;}
    let point=fract(pos/extent)*extent;
    let coord=point/extent*data[3].xy;
    let bin=vec2i(floor(coord));
    if(data[index(bin,grid)].z>0.0){return vec3f(0.26,0.29,0.34);}
    if(style==3.0){
        let e=field(coord-0.5,grid,0u);
        return tanh(vec3f(e.y*1.4,e.x*0.95+e.y*0.75,e.x*1.25)*max(exposure,0.05));
    }
    if(style==4.0){
        let s=field(coord-0.5,grid,u32(grid.x*grid.y));
        let a=max(s,vec4f(0));
        let b=max(-s,vec4f(0));
        let rgb=(a.xyz+0.65*vec3f(a.w,b.w,b.x)+0.45*vec3f(b.y,b.z,a.w))*(0.28*max(exposure,0.05));
        let m=max(0.000001,max(rgb.x,max(rgb.y,rgb.z)));
        return rgb*tanh(m)/m;
    }
    let dark=style==1.0;
    let radius=select(max(0.75,data[1].w*scale),clamp(data[1].w*scale*1.10,0.75,4.5),dark);
    let reach=select(radius*2.0,radius*2.15,dark);
    let span=min(grid,vec2i(ceil(min(vec2f(grid),data[3].xy/extent*(reach/scale)))));
    var start=bin-span;
    if(clamp_y){start.y=max(0,start.y);}
    let finish=min(bin+span,start+grid-1);
    let sigma=max(vec2f(0.42,1.05),radius*vec2f(0.48,1.45));
    var sum=vec4f(0);
    var closest=0u;
    var first=1e30;
    var second=1e30;
    var local=vec2f(0);
    for(var y=start.y;y<=finish.y;y++){
        if(clamp_y && (y<0 || y>=grid.y)){continue;}
        for(var x=start.x;x<=finish.x;x++){
            var i=bitcast<u32>(data[index(vec2i(x,y),grid)].w);
            while(i!=0u){
                let cell=data[i];
                var d=point-cell.xy;
                d-=round(d/extent)*extent*vec2f(1,select(1.0,0.0,clamp_y));
                d*=scale;
                let ds=dot(d,d);
                if(dark && ds<=reach*reach){
                    let lum=(0.48+0.62*tanh(cell.z*0.28))*(0.78+0.30*min(length(data[i+2u]),1.4));
                    let weight=exp(-0.5*ds/(sigma*sigma));
                    sum+=vec4f(colour(i),1)*lum*(weight.x+0.30*weight.y);
                }else if(!dark){
                    if(ds<first || (ds==first && i>closest)){
                        second=first;
                        first=ds;
                        local=d/radius;
                        closest=i;
                    }else{second=min(second,ds);}
                }
                i=bitcast<u32>(cell.w);
            }
        }
    }
    if(dark && sum.w>1e-6){
        let density=sum.w*exposure;
        let hot=clamp((density-2.6)*0.055,0.0,0.22);
        return mix(sum.xyz/sum.w,vec3f(1,0.99,0.95),hot)*pow(saturate(1.0-exp(-density*1.45)),0.86);
    }
    if(closest==0u || first>radius*radius){return black;}
    let edge=min(radius-sqrt(first),0.5*(sqrt(second)-sqrt(first)));
    let bevel=mix(0.48,1.0,smoothstep(0.0,max(0.8,radius*0.16),edge));
    let normal=vec3f(local,sqrt(max(0.0,1.0-dot(local,local))));
    let light=0.68+0.47*max(0.0,dot(normal,vec3f(-0.45,-0.55,0.70)));
    return colour(closest)*exposure*mix(1.0,light*bevel,smoothstep(1.0,5.0,radius));
}
@compute @workgroup_size(16,16)
fn picture(@builtin(global_invocation_id) id:vec3u){
    let size=vec2u(data[0].xy);
    if(any(id.xy>=size)){return;}
    pixels[id.y*size.x+id.x]=pack4x8unorm(vec4f(shade(vec2f(id.xy)+0.5),1));
}
