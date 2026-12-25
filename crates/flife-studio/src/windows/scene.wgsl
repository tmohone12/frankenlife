// FrankenManim's planar Studio camera. Each instance is a surface triangle
// or a camera-facing dot. Both share one ordered premultiplied blend pass.
@group(0) @binding(0) var<storage, read> scene: array<vec4f>;
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) @interpolate(flat) base: u32,
    @location(3) point: vec3f,
}

@vertex
fn vertex(@builtin(vertex_index) v:u32, @builtin(instance_index) i:u32) -> Vertex {
    let indices=bitcast<u32>(scene[3].w);
    let base=bitcast<vec4u>(scene[indices+i/4u])[i%4u];
    let tag=scene[base];
    var o:Vertex;
    o.base=base;
    if (tag.x==1.0) {
        let dot=scene[base+1u];
        let axis=normalize(scene[1].xyz-dot.xyz);
        let right=normalize(cross(vec3f(0,1,1),axis));
        let up=normalize(cross(axis,right));
        let corner=array<vec2f,6>(vec2f(-1,-1),vec2f(-1,1),vec2f(1,-1),
                                  vec2f(1,-1),vec2f(-1,1),vec2f(1,1))[v];
        o.uv=corner;
        o.color=scene[base+2u];
        o.point=dot.xyz+dot.w*(corner.x*right+corner.y*up);
        let w=1.0-o.point.z*scene[3].z;
        o.position=vec4f(o.point.xy*scene[3].xy,0.5*w,w);
    } else {
        // The second triangle is degenerate on mesh instances.
        let j=min(v,2u);
        let p=scene[base+1u+j];
        o.position=vec4f(p.xy,0.5,1.0);
        o.uv=p.zw;
        o.color=scene[base+4u+j];
    }
    return o;
}

fn encode(x:vec3f)->vec3f{
    return select(1.055*pow(max(x,vec3f(0)),vec3f(1.0/2.4))-0.055,12.92*x,x<=vec3f(0.0031308));
}
fn decode(x:vec3f)->vec3f{
    return select(pow(max((x+0.055)/1.055,vec3f(0)),vec3f(2.4)),x/12.92,x<=vec3f(0.04045));
}

fn texel(tag:vec4f, xy:vec2i)->vec4f{
    let size=vec2i(tag.zw);
    let p=select(((xy%size)+size)%size,clamp(xy,vec2i(0),size-1),tag.x==3.0);
    return scene[bitcast<u32>(tag.y)+u32(p.y*size.x+p.x)];
}
@fragment
fn fragment(p:Vertex)->@location(0) vec4f {
    let tag=scene[p.base];
    var c=p.color;
    if (tag.x>=2.0){
        let uv=p.uv*tag.zw-0.5;
        let a=vec2i(floor(uv));
        let t=fract(uv);
        return mix(mix(texel(tag,a),texel(tag,a+vec2i(1,0)),t.x),
                   mix(texel(tag,a+vec2i(0,1)),texel(tag,a+vec2i(1,1)),t.x),t.y)*c.a;
    }
    if(tag.x==1.0){
        let r=length(p.uv);
        if(r>1.0){discard;}
        let sphere=scene[p.base+1u];
        let light=scene[p.base+3u];
        c.a*=smoothstep(0.0,max(tag.y*scene[2].w/sphere.w,1e-10),1.0-r);
        if(light.w>0.0){c.a*=pow(1.0-r,light.w);}
        if(any(light.xyz!=vec3f(0))){
            let eye=scene[1].xyz;
            let hit=p.point+normalize(eye-sphere.xyz)*sphere.w*sqrt(max(0.0,1.0-r*r));
            let n=normalize(hit-sphere.xyz);
            let l=normalize(scene[2].xyz-hit);
            let d=dot(l,n);
            let spec=1.0-dot(reflect(-l,n),normalize(eye-hit));
            let brightness=max(d,0.0)*light.x+light.y*exp(-3.0*spec*spec);
            let rgb=mix(encode(c.rgb),vec3f(1),brightness)*(1.0-max(-d,0.0)*light.z);
            c=vec4f(decode(rgb),c.a);
        }
    }
    return vec4f(c.rgb*c.a,c.a);
}

@group(0) @binding(1) var source:texture_2d<f32>;
@group(0) @binding(2) var<storage,read_write> blur:array<vec2u>;
@group(0) @binding(3) var<storage,read_write> output:array<u32>;
fn tap(i:u32)->f32{return scene[4u+i/4u][i%4u];}
@compute @workgroup_size(16,16)
fn horizontal(@builtin(global_invocation_id) id:vec3u){
    let size=vec2u(scene[0].xy);
    if(any(id.xy>=size)){return;}
    var sum=vec4f(0);
    let taps=u32(scene[0].z);
    for(var i=0u;i<taps;i++){
        let x=clamp(i32(id.x+i)-i32(taps/2u),0,i32(size.x)-1);
        sum+=tap(i)*textureLoad(source,vec2i(x,i32(id.y)),0);
    }
    blur[id.y*size.x+id.x]=vec2u(pack2x16float(sum.xy),pack2x16float(sum.zw));
}
@compute @workgroup_size(16,16)
fn finish(@builtin(global_invocation_id) id:vec3u){
    let size=vec2u(scene[0].xy);
    if(any(id.xy>=size)){return;}
    var c=textureLoad(source,vec2i(id.xy),0);
    let taps=u32(scene[0].z);
    if(taps>0u){
        var sum=vec4f(0);
        for(var i=0u;i<taps;i++){
            let y=u32(clamp(i32(id.y+i)-i32(taps/2u),0,i32(size.y)-1));
            let pair=blur[y*size.x+id.x];
            sum+=tap(i)*vec4f(unpack2x16float(pair.x),unpack2x16float(pair.y));
        }
        c=mix(c,sum,scene[0].w);
    }
    output[id.y*size.x+id.x]=pack4x8unorm(vec4f(encode(c.rgb/max(c.a,1e-8)),c.a));
}
