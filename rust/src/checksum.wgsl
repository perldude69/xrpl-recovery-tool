// WGSL shader for BIP39 checksum validation
// Optimized for 24-word mnemonics (256-bit entropy)

struct Config {
    num_missing: u32,
    pos1: u32,
    pos2: u32,
    pos3: u32,
}

@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var<storage, read> base_entropy: array<u32, 9>; // 33 bytes as 9 u32s
@group(0) @binding(2) var<storage, read_write> hit_count: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> hits: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> K: array<u32, 64>;

fn rotr(x: u32, n: u32) -> u32 {
    return (x >> n) | (x << (32u - n));
}

fn get_byte(entropy: ptr<function, array<u32, 9>>, idx: u32) -> u32 {
    let u32_idx = idx >> 2u;
    let byte_in_u32 = idx & 3u;
    return ((*entropy)[u32_idx] >> (byte_in_u32 << 3u)) & 0xFFu;
}

fn set_byte(entropy: ptr<function, array<u32, 9>>, idx: u32, val: u32) {
    let u32_idx = idx >> 2u;
    let byte_in_u32 = idx & 3u;
    let mask = ~(0xFFu << (byte_in_u32 << 3u));
    (*entropy)[u32_idx] = ((*entropy)[u32_idx] & mask) | ((val & 0xFFu) << (byte_in_u32 << 3u));
}

fn update_entropy(entropy: ptr<function, array<u32, 9>>, pos: u32, word_idx: u32) {
    let bit_pos = pos * 11u;
    let byte_idx = bit_pos >> 3u;
    let bit_offset = bit_pos & 7u;
    let val = word_idx & 0x7FFu;

    var chunk = (get_byte(entropy, byte_idx) << 16u) | (get_byte(entropy, byte_idx + 1u) << 8u);
    if (byte_idx + 2u < 33u) {
        chunk |= get_byte(entropy, byte_idx + 2u);
    }

    let shift = 13u - bit_offset; // 24 - 11 - bit_offset
    let mask = 0x7FFu << shift;
    chunk = (chunk & ~mask) | (val << shift);

    set_byte(entropy, byte_idx, (chunk >> 16u) & 0xFFu);
    set_byte(entropy, byte_idx + 1u, (chunk >> 8u) & 0xFFu);
    if (byte_idx + 2u < 33u) {
        set_byte(entropy, byte_idx + 2u, chunk & 0xFFu);
    }
}

fn sha256_check(entropy: ptr<function, array<u32, 9>>) -> bool {
    var h = array<u32, 8>(
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    );

    var w: array<u32, 64>;
    // Initialize first 16 words from entropy (Big Endian for SHA-256)
    for (var i = 0u; i < 8u; i = i + 1u) {
        let b0 = get_byte(entropy, i * 4u);
        let b1 = get_byte(entropy, i * 4u + 1u);
        let b2 = get_byte(entropy, i * 4u + 2u);
        let b3 = get_byte(entropy, i * 4u + 3u);
        w[i] = (b0 << 24u) | (b1 << 16u) | (b2 << 8u) | b3;
    }
    
    // BIP39 Padding: 0x80 followed by zeros, then length (256 bits)
    w[8] = 0x80000000u;
    for (var i = 9u; i < 15u; i = i + 1u) {
        w[i] = 0u;
    }
    w[15] = 256u; // length in bits

    for (var i = 16u; i < 64u; i = i + 1u) {
        let s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        let s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    var a = h[0]; var b = h[1]; var c = h[2]; var d = h[3];
    var e = h[4]; var f = h[5]; var g = h[6]; var h_val = h[7];

    for (var i = 0u; i < 64u; i = i + 1u) {
        let S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
        let ch = (e & f) ^ (~e & g);
        let temp1 = h_val + S1 + ch + K[i] + w[i];
        let S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = S0 + maj;

        h_val = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    h[0] = h[0] + a;
    
    let expected = (h[0] >> 24u) & 0xFFu;
    let actual = get_byte(entropy, 32u);
    
    return expected == actual;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tid = global_id.x;
    
    var idx1 = 0u;
    var idx2 = 0u;
    var combinations = 0u;
    
    if (config.num_missing == 1u) {
        combinations = 2048u;
        idx1 = tid;
    } else if (config.num_missing == 2u) {
        combinations = 4194304u;
        idx1 = tid / 2048u;
        idx2 = tid % 2048u;
    } else {
        return;
    }

    if (tid >= combinations) { return; }

    var entropy: array<u32, 9>;
    for (var i = 0u; i < 9u; i = i + 1u) {
        entropy[i] = base_entropy[i];
    }
    
    update_entropy(&entropy, config.pos1, idx1);
    if (config.num_missing > 1u) {
        update_entropy(&entropy, config.pos2, idx2);
    }
    
    if (sha256_check(&entropy)) {
        let count = atomicAdd(&hit_count, 1u);
        if (count < 1024u) {
            hits[count] = vec2<u32>(idx1, idx2);
        }
    }
}
