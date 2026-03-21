use ripemd160::{Ripemd160, Digest};

fn main() {
    let data = [0u8; 32];
    let hash = Ripemd160::digest(&data);
    println!("RIPEMD160 hash: {:?}", hash);
}