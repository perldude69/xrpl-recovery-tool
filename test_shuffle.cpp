#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
using namespace std;

int main() {
    // CPU version shuffle
    vector<int> pos(24);
    iota(pos.begin(), pos.end(), 0);
    mt19937 g1(12345);
    shuffle(pos.begin(), pos.end(), g1);
    cout << "CPU shuffle result: ";
    for(int i=0; i<24; i++) cout << pos[i] << " ";
    cout << endl;
    
    // GPU version shuffle  
    vector<int> pos2(24);
    iota(pos2.begin(), pos2.end(), 0);
    mt19937 g2(12345);
    shuffle(pos2.begin(), pos2.end(), g2);
    cout << "GPU shuffle result: ";
    for(int i=0; i<24; i++) cout << pos2[i] << " ";
    cout << endl;
    
    // Check if same
    cout << "Are they equal? " << (pos == pos2 ? "YES" : "NO") << endl;
    
    return 0;
}
