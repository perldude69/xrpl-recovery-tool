// WGSL shader for BIP39 Checksum Validation
// Optimized for 24-word mnemonics (256-bit entropy)

struct Config {
    num_missing: u32,
    pos1: u32,
    pos2: u32,
    pos3: u32,
    pos4: u32,
    base_idx: u32, // Offset for chunked processing
}

@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var<storage, read> base_entropy: array<u32, 9>;
@group(0) @binding(2) var<storage, read_write> hit_count: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> hits: array<vec4<u32>>; // (idx1, idx2, idx3, idx4)
@group(0) @binding(4) var<storage, read> K: array<u32, 64>; // SHA-256 constants

fn rotr32(x: u32, n: u32) -> u32 {
    return (x >> n) | (x << (32u - n));
}

fn get_entropy_byte(entropy: ptr<function, array<u32, 9>>, idx: u32) -> u32 {
    return ((*entropy)[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
}

fn set_entropy_byte(entropy: ptr<function, array<u32, 9>>, idx: u32, val: u32) {
    let u32_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    (*entropy)[u32_idx] = ((*entropy)[u32_idx] & ~(0xFFu << shift)) | ((val & 0xFFu) << shift);
}

fn update_entropy(entropy: ptr<function, array<u32, 9>>, pos: u32, word_idx: u32) {
    let bit_pos = pos * 11u;
    let byte_idx = bit_pos >> 3u;
    let bit_offset = bit_pos & 7u;
    let val = word_idx & 0x7FFu;

    var chunk = (get_entropy_byte(entropy, byte_idx) << 16u) | (get_entropy_byte(entropy, byte_idx + 1u) << 8u);
    if (byte_idx + 2u < 33u) { chunk |= get_entropy_byte(entropy, byte_idx + 2u); }

    let shift = 13u - bit_offset;
    chunk = (chunk & ~(0x7FFu << shift)) | (val << shift);

    set_entropy_byte(entropy, byte_idx, (chunk >> 16u) & 0xFFu);
    set_entropy_byte(entropy, byte_idx + 1u, (chunk >> 8u) & 0xFFu);
    if (byte_idx + 2u < 33u) { set_entropy_byte(entropy, byte_idx + 2u, chunk & 0xFFu); }
}

fn sha256_check(entropy: ptr<function, array<u32, 9>>) -> bool {
    var h = array<u32, 8>(0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u);
    var w: array<u32, 64>;
    
    // BIP39 entropy is 32 bytes (8 u32s)
    for (var i = 0u; i < 8u; i = i + 1u) {
        let b0 = get_entropy_byte(entropy, i * 4u);
        let b1 = get_entropy_byte(entropy, i * 4u + 1u);
        let b2 = get_entropy_byte(entropy, i * 4u + 2u);
        let b3 = get_entropy_byte(entropy, i * 4u + 3u);
        w[i] = (b0 << 24u) | (b1 << 16u) | (b2 << 8u) | b3;
    }
    
    // Padding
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
        let temp1 = hv + S1 + ch + K[i] + w[i];
        let S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = S0 + maj;

        hv = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    let expected = ((h[0] + a) >> 24u) & 0xFFu;
    let actual = get_entropy_byte(entropy, 32u);
    return expected == actual;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tid = global_id.y * 2048u + global_id.x;
    
    // Support 1-4 missing words by mapping global ID to indices
    var indices = array<u32, 4>(0u, 0u, 0u, 0u);
    var combinations = 0u;
    
    if (config.num_missing == 1u) {
        combinations = 2048u;
        indices[0] = tid;
    } else if (config.num_missing == 2u) {
        combinations = 4194304u;
        indices[0] = tid / 2048u;
        indices[1] = tid % 2048u;
    } else if (config.num_missing == 3u) {
        combinations = 4194304u; // Process in chunks of 2 words
        indices[0] = config.base_idx; // First word fixed per chunk
        indices[1] = tid / 2048u;
        indices[2] = tid % 2048u;
    } else if (config.num_missing == 4u) {
        combinations = 4194304u;
        // Fix first two words per chunk
        indices[0] = config.base_idx / 2048u;
        indices[1] = config.base_idx % 2048u;
        indices[2] = tid / 2048u;
        indices[3] = tid % 2048u;
    }

    if (tid >= combinations) { return; }

    var entropy = base_entropy;
    update_entropy(&entropy, config.pos1, indices[0]);
    if (config.num_missing > 1u) { update_entropy(&entropy, config.pos2, indices[1]); }
    if (config.num_missing > 2u) { update_entropy(&entropy, config.pos3, indices[2]); }
    if (config.num_missing > 3u) { update_entropy(&entropy, config.pos4, indices[3]); }
    
    if (sha256_check(&entropy)) {
        let count = atomicAdd(&hit_count, 1u);
        if (count < 1024u) {
            hits[count] = vec4<u32>(indices[0], indices[1], indices[2], indices[3]);
        }
    }
}
