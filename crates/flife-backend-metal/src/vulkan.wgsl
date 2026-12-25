// A group owns one controller. Adjacent lanes read adjacent neurons from
// the same input column. No cross-neuron reduction or shared parameters.
override inputs: u32;
override first: u32;
override second: u32;
override outputs: u32;
override compact: bool;

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> jobs: array<u32>;
@group(0) @binding(2) var<storage, read_write> results: array<u32>;
var<workgroup> a: array<f32, 128>;
var<workgroup> b: array<f32, 128>;
var<workgroup> uncertain: atomic<u32>;

fn weight(i: u32) -> f32 {
    if (compact) {
        return unpack2x16float(weights[i >> 1u])[i & 1u];
    }
    return bitcast<f32>(weights[i]);
}

// The host supplies all ones. Making the intermediate bits observable
// prevents a fused multiply-add or reassociation of the running sum.
fn rounded(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) & jobs[0]);
}

fn hidden(z: f32) -> f32 {
    if ((bitcast<u32>(z) & 0x7fffffffu) >= 0x7f800000u) {
        atomicStore(&uncertain, 1u);
        return 0.0;
    }
    if (abs(z) >= 10.0) { return sign(z); }
    // Stay out of the range where the next layer could flush a
    // nonzero product to zero on devices without gradual underflow.
    if (z != 0.0 && abs(z) < 1e-22) { atomicStore(&uncertain, 1u); }
    if (abs(z) < 0.0001220703125) { return z; }

    // The core's [9/10] Pade on |z|/8 <= 1.25, then three applications
    // of tanh(2x) = 2t/(1+t²). Defer the entire organism if the error
    // interval can straddle an F32 rounding boundary.
    let x = f64(z) * 0.125lf;
    let t = x*x;
    let p = 654729075.0lf + t*(91891800.0lf + t*(2837835.0lf + t*(25740.0lf + t*55.0lf)));
    let q = 654729075.0lf + t*(310134825.0lf + t*(18918900.0lf + t*(315315.0lf + t*(1485.0lf + t))));
    var y = x*p/q;
    for (var k = 0u; k < 3u; k++) {
        y = (2.0lf*y)/(1.0lf+y*y);
    }
    let margin = abs(y)*2.0e-12lf;
    if (f32(y - margin) != f32(y + margin)) { atomicStore(&uncertain, 1u); }
    return f32(y);
}

@compute @workgroup_size(64)
fn forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = 2u + group.x*(inputs+1u);
    let base = jobs[row];
    for (var j = lane; j < inputs; j += 64u) {
        a[j] = bitcast<f32>(jobs[row+1u+j]);
    }
    workgroupBarrier();
    for (var n = lane; n < first; n += 64u) {
        var z = weight(base + inputs*first+n);
        for (var j = 0u; j < inputs; j++) {
            z = rounded(z + rounded(weight(base + j*first+n) * a[j]));
        }
        b[n] = hidden(z);
    }
    workgroupBarrier();
    let middle = base + (inputs+1u)*first;
    for (var n = lane; n < second; n += 64u) {
        var z = weight(middle + first*second+n);
        for (var j = 0u; j < first; j++) {
            z = rounded(z + rounded(weight(middle + j*second+n) * b[j]));
        }
        a[n] = hidden(z);
    }
    workgroupBarrier();
    let last = middle + (first+1u)*second;
    let dst = group.x*(outputs+1u);
    if (lane == 0u) { results[dst] = atomicLoad(&uncertain); }
    for (var n = lane; n < outputs; n += 64u) {
        var z = weight(last + second*outputs+n);
        for (var j = 0u; j < second; j++) {
            z = rounded(z + rounded(weight(last + j*outputs+n) * a[j]));
        }
        results[dst+1u+n] = bitcast<u32>(z);
    }
}
