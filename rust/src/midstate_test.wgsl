// WGSL shader for SHA-512 Midstate Lookup Test
// This demonstrates the "Short Cut" optimization for BIP39/PBKDF2

struct Config {
    num_entries: u32,
    chunk_idx: u32,
}

@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var<storage, read> midstate_map: array<u32>; // Precomputed states
@group(0) @binding(2) var<storage, read_write> results: array<u32>; // Final hashes
@group(0) @binding(3) var<storage, read> K: array<u32, 160>; // SHA-512 constants (80 x 2 u32s)

// Using 32-bit emulated math for 64-bit SHA-512
// Each u64 is represented as [low, high] u32s (vec2<u32>)

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    let carry = u32(low < a.x);
    let high = a.y + b.y + carry;
    return vec2<u32>(low, high);
}

fn rotr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n % 64u;
    if (s == 0u) { return a; }
    if (s < 32u) {
        let low = (a.x >> s) | (a.y << (32u - s));
        let high = (a.y >> s) | (a.x << (32u - s));
        return vec2<u32>(low, high);
    } else if (s == 32u) {
        return vec2<u32>(a.y, a.x);
    } else {
        let s2 = s - 32u;
        let low = (a.y >> s2) | (a.x << (32u - s2));
        let high = (a.x >> s2) | (a.y << (32u - s2));
        return vec2<u32>(low, high);
    }
}

fn shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n < 32u) {
        let low = (a.x >> n) | (a.y << (32u - n));
        let high = a.y >> n;
        return vec2<u32>(low, high);
    } else if (n < 64u) {
        let low = a.y >> (n - 32u);
        return vec2<u32>(low, 0u);
    } else {
        return vec2<u32>(0u, 0u);
    }
}

fn xor64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return a ^ b; }
fn and64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return a & b; }
fn not64(a: vec2<u32>) -> vec2<u32> { return ~a; }

fn ch64(x: vec2<u32>, y: vec2<u32>, z: vec2<u32>) -> vec2<u32> {
    return xor64(and64(x, y), and64(not64(x), z));
}

fn maj64(x: vec2<u32>, y: vec2<u32>, z: vec2<u32>) -> vec2<u32> {
    return xor64(xor64(and64(x, y), and64(x, z)), and64(y, z));
}

fn s0_64(x: vec2<u32>) -> vec2<u32> {
    return xor64(xor64(rotr64(x, 28u), rotr64(x, 34u)), rotr64(x, 39u));
}

fn s1_64(x: vec2<u32>) -> vec2<u32> {
    return xor64(xor64(rotr64(x, 14u), rotr64(x, 18u)), rotr64(x, 41u));
}

fn g0_64(x: vec2<u32>) -> vec2<u32> {
    return xor64(xor64(rotr64(x, 1u), rotr64(x, 8u)), shr64(x, 7u));
}

fn g1_64(x: vec2<u32>) -> vec2<u32> {
    return xor64(xor64(rotr64(x, 19u), rotr64(x, 61u)), shr64(x, 6u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tid = global_id.x;
    if (tid >= config.num_entries) { return; }

    var h: array<vec2<u32>, 8>;
    let map_base = tid * 16u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        h[i] = vec2<u32>(midstate_map[map_base + i * 2u], midstate_map[map_base + i * 2u + 1u]);
    }

    var w: array<vec2<u32>, 80>;
    for (var i = 0u; i < 16u; i = i + 1u) {
        w[i] = vec2<u32>(tid + i, 0u); 
    }

    for (var i = 16u; i < 80u; i = i + 1u) {
        w[i] = add64(add64(g1_64(w[i - 2u]), w[i - 7u]), add64(g0_64(w[i - 15u]), w[i - 16u]));
    }

    var a = h[0]; var b = h[1]; var c = h[2]; var d = h[3];
    var e = h[4]; var f = h[5]; var g = h[6]; var h_v = h[7];

    for (var i = 0u; i < 80u; i = i + 1u) {
        let t1 = add64(add64(add64(h_v, s1_64(e)), ch64(e, f, g)), add64(vec2<u32>(K[i * 2u], K[i * 2u + 1u]), w[i]));
        let t2 = add64(s0_64(a), maj64(a, b, c));
        h_v = g; g = f; f = e; e = add64(d, t1);
        d = c; c = b; b = a; a = add64(t1, t2);
    }

    let res_base = tid * 16u;
    let res0 = add64(h[0], a);
    results[res_base + 0u] = res0.x;
    results[res_base + 1u] = res0.y;
}
