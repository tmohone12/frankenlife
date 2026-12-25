// One ordered dense layer per dispatch. The host applies exact tanh.
override inputs:u32;
override first:u32;
override second:u32;
override outputs:u32;
override compact:bool;
@group(0) @binding(0) var<storage,read> weights:array<u32>;
@group(0) @binding(1) var<storage,read> jobs:array<u32>;
@group(0) @binding(2) var<storage,read_write> results:array<u32>;

fn weight(i:u32)->f32 {
    if(compact){return unpack2x16float(weights[i>>1u])[i&1u];}
    return bitcast<f32>(weights[i]);
}
fn rounded(x:f32)->f32 {return bitcast<f32>(bitcast<u32>(x)&jobs[0]);}

@compute @workgroup_size(64)
fn forward(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
    let row=2u+g.x*(1u+max(inputs,max(first,second)));
    let phase=jobs[1];
    var ni=inputs;
    var no=first;
    var base=jobs[row];
    if(phase>=1u){base+=(ni+1u)*no; ni=first; no=second;}
    if(phase==2u){base+=(ni+1u)*no; ni=second; no=outputs;}
    let skip=jobs[row]==0xffffffffu;
    let flag=select(0u,1u,phase==2u);
    let dst=g.x*(no+flag);
    if(lane==0u && flag==1u){results[dst]=select(0u,1u,skip);}
    for(var n=lane;n<no;n+=64u){
        var z=0.0;
        if(!skip){
            z=weight(base+ni*no+n);
            for(var j=0u;j<ni;j++){
                z=rounded(z+rounded(weight(base+j*no+n)*bitcast<f32>(jobs[row+1u+j])));
            }
        }
        results[dst+flag+n]=bitcast<u32>(z);
    }
}
