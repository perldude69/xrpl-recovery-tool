// WGSL shader for BIP39 Checksum + PBKDF2 foundation
// Optimized for flexibility and high throughput

struct Config {
    num_missing: u32,
    pos1: u32,
    pos2: u32,
    pos3: u32,
    pos4: u32,
    base_idx: u32, 
}

@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var<storage, read> base_entropy: array<u32, 9>;
@group(0) @binding(2) var<storage, read_write> hit_count: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> hits: array<vec4<u32>>; 
@group(0) @binding(4) var<storage, read> K256: array<u32, 64>;
@group(0) @binding(5) var<storage, read> K512: array<u32, 160>;

// SHA-256 Math
fn rotr32(x: u32, n: u32) -> u32 { return (x >> n) | (x << (32u - n)); }
fn get_byte(entropy: ptr<function, array<u32, 9>>, idx: u32) -> u32 {
    return ((*entropy)[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
}
fn set_byte(entropy: ptr<function, array<u32, 9>>, idx: u32, val: u32) {
    let u32_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    (*entropy)[u32_idx] = ((*entropy)[u32_idx] & ~(0xFFu << shift)) | ((val & 0xFFu) << shift);
}
fn update_entropy(entropy: ptr<function, array<u32, 9>>, pos: u32, word_idx: u32) {
    let bit_pos = pos * 11u;
    let byte_idx = bit_pos >> 3u;
    let bit_offset = bit_pos & 7u;
    let val = word_idx & 0x7FFu;
    var chunk = (get_byte(entropy, byte_idx) << 16u) | (get_byte(entropy, byte_idx + 1u) << 8u);
    if (byte_idx + 2u < 33u) { chunk |= get_byte(entropy, byte_idx + 2u); }
    let shift = 13u - bit_offset;
    chunk = (chunk & ~(0x7FFu << shift)) | (val << shift);
    set_byte(entropy, byte_idx, (chunk >> 16u) & 0xFFu);
    set_byte(entropy, byte_idx + 1u, (chunk >> 8u) & 0xFFu);
    if (byte_idx + 2u < 33u) { set_byte(entropy, byte_idx + 2u, chunk & 0xFFu); }
}

fn sha256_check(entropy: ptr<function, array<u32, 9>>) -> bool {
    var h = array<u32, 8>(0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u);
    var w: array<u32, 64>;
    for (var i = 0u; i < 8u; i = i + 1u) {
        w[i] = (get_byte(entropy, i * 4u) << 24u) | (get_byte(entropy, i * 4u + 1u) << 16u) |
               (get_byte(entropy, i * 4u + 2u) << 8u) | get_byte(entropy, i * 4u + 3u);
    }
    w[8] = 0x80000000u;
    for (var i = 9u; i < 15u; i = i + 1u) { w[i] = 0u; }
    w[15] = 256u;
    for (var i = 16u; i < 64u; i = i + 1u) {
        let s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        let s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    var a = h[0]; var b = h[1]; var c = h[2]; var d = h[3];
    var e = h[4]; var f = h[5]; var g = h[6]; var hv = h[7];
    for (var i = 0u; i < 64u; i = i + 1u) {
        let S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        let ch = (e & f) ^ (~e & g);
        let temp1 = hv + S1 + ch + K256[i] + w[i];
        let S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = S0 + maj;
        hv = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    let expected = ((h[0] + a) >> 24u) & 0xFFu;
    return expected == get_byte(entropy, 32u);
}

// SHA-512 Math (for PBKDF2)
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + u32(low < a.x));
}
fn rotr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    let s = n % 64u;
    if (s == 0u) { return a; }
    if (s < 32u) { return vec2<u32>((a.x >> s) | (a.y << (32u - s)), (a.y >> s) | (a.x << (32u - s))); }
    if (s == 32u) { return vec2<u32>(a.y, a.x); }
    let s2 = s - 32u; return vec2<u32>((a.y >> s2) | (a.x << (32u - s2)), (a.x >> s2) | (a.y << (32u - s2)));
}
fn shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n < 32u) { return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n); }
    return vec2<u32>(a.y >> (n - 32u), 0u);
}
fn ch64(x: vec2<u32>, y: vec2<u32>, z: vec2<u32>) -> vec2<u32> { return (x & y) ^ (~x & z); }
fn maj64(x: vec2<u32>, y: vec2<u32>, z: vec2<u32>) -> vec2<u32> { return (x & y) ^ (x & z) ^ (y & z); }
fn s1_64(x: vec2<u32>) -> vec2<u32> { return rotr64(x, 14u) ^ rotr64(x, 18u) ^ rotr64(x, 41u); }
fn s0_64(x: vec2<u32>) -> vec2<u32> { return rotr64(x, 28u) ^ rotr64(x, 34u) ^ rotr64(x, 39u); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    var idx = array<u32, 4>(0u, 0u, 0u, 0u);
    if (config.num_missing == 1u) {
        if (global_id.x >= 2048u) { return; }
        idx[0] = global_id.x;
    } else if (config.num_missing == 2u) {
        if (global_id.x >= 2048u || global_id.y >= 2048u) { return; }
        idx[0] = global_id.y;
        idx[1] = global_id.x;
    } else if (config.num_missing == 3u) {
        if (global_id.x >= 2048u || global_id.y >= 2048u || global_id.z >= 64u) { return; }
        idx[0] = config.base_idx + global_id.z;
        idx[1] = global_id.y;
        idx[2] = global_id.x;
    } else if (config.num_missing == 4u) {
        if (global_id.x >= 2048u || global_id.y >= 2048u || global_id.z >= 64u) { return; }
        let base = config.base_idx + global_id.z;
        idx[0] = base / 2048u;
        idx[1] = base % 2048u;
        idx[2] = global_id.y;
        idx[3] = global_id.x;
    }

    if (idx[0] >= 2048u) { return; }

    var entropy = base_entropy;
    update_entropy(&entropy, config.pos1, idx[0]);
    if (config.num_missing > 1u) { update_entropy(&entropy, config.pos2, idx[1]); }
    if (config.num_missing > 2u) { update_entropy(&entropy, config.pos3, idx[2]); }
    if (config.num_missing > 3u) { update_entropy(&entropy, config.pos4, idx[3]); }
    
    if (sha256_check(&entropy)) {
        let count = atomicAdd(&hit_count, 1u);
        if (count < 4096u) {
            hits[count] = vec4<u32>(idx[0], idx[1], idx[2], idx[3]);
        }
    }
}
