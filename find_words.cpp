#include <iostream>
#include <cstring>
using namespace std;
extern const char* BIP39_WORDS[2048];
int main() {
    for(int i=0; i<2048; i++) {
        if (strcmp(BIP39_WORDS[i], "arch") == 0) cout << "arch index: " << i << endl;
        if (strcmp(BIP39_WORDS[i], "drum") == 0) cout << "drum index: " << i << endl;
    }
    return 0;
}
