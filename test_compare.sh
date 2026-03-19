#!/bin/bash
# Use a fixed seed for both CPU and GPU to test the same mnemonic
export HIP_LAUNCH_BLOCKING=1

# Create a test that uses fixed test data
cat > test_fixed.cpp << 'SRCEOF'
#include <iostream>
#include <vector>
#include <cstring>
#include <random>
using namespace std;

int main() {
    // Fixed seed for reproducibility
    mt19937 g(42);  // Fixed seed!
    
    // Generate random entropy
    uint8_t ent[32];
    for(int i=0; i<32; i++) ent[i] = i;  // Fixed entropy for testing
    
    // Generate indices
    vector<int> bits;
    for (int i = 0; i < 32; i++) for (int j = 7; j >= 0; j--) bits.push_back((ent[i] >> j) & 1);
    
    // Generate mnemonic
    cout << "TEST_FIXED:seed=42,ent=0x" << hex;
    for(int i=0; i<8; i++) cout << (int)ent[i];
    cout << dec << endl;
    
    return 0;
}
SRCEOF

g++ -o test_fixed test_fixed.cpp
./test_fixed
