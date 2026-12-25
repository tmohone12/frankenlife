// One workgroup per live identity. Keep the rounded bits of each operation
// observable to prevent contraction. Input slot zero holds the host mask.
override ni: u32;
override nh: u32;
override no: u32;
override skip: u32;
override stride: u32;
@group(0) @binding(0) var<storage,read> genes: array<u32>;
@group(0) @binding(1) var<storage,read> data: array<u32>;
@group(0) @binding(2) var<storage,read_write> result: array<f32>;

fn weight(i: u32) -> f32 { return unpack2x16float(genes[i >> 1u])[i & 1u]; }
fn value(i: u32) -> f32 { return bitcast<f32>(data[i]); }
fn rounded(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) & data[0]); }
fn add(z: f32, w: u32, x: u32) -> f32 {
    return rounded(z + rounded(weight(w) * value(x)));
}

@compute @workgroup_size(32)
fn first(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let x = 1u + g.x * (ni+1u);
    let base = data[x]*stride;
    for (var k=t; k<nh; k+=32u) {
        var z=weight(base+ni*nh+k);
        for (var j=0u; j<ni; j++) { z=add(z,base+j*nh+k,x+1u+j); }
        result[g.x*nh+k]=z;
    }
}

@compute @workgroup_size(32)
fn last(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let x = 1u + g.x * (nh+1u+select(0u,ni,skip>0u));
    let base = data[x]*stride+(ni+1u)*nh;
    for (var k=t; k<no; k+=32u) {
        var z=weight(base+nh*no+k);
        for (var j=0u; j<nh; j++) { z=add(z,base+j*no+k,x+1u+j); }
        if (k<skip) {
            let s=base+(nh+1u)*no;
            for (var j=0u; j<ni; j++) { z=add(z,s+j*skip+k,x+1u+nh+j); }
        }
        result[g.x*no+k]=z;
    }
}
