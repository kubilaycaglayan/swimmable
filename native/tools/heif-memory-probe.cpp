#include "image.h"
#include <fstream>
#include <iostream>
#include <string>
int main(int argc,char** argv) {
    if(argc!=2)return 2;
    for(int i=0;i<10;++i) {
        auto image=swimmable::decode_heif(argv[1]);
        image=swimmable::Image{};
        std::ifstream status("/proc/self/status");std::string line;
        while(std::getline(status,line))if(line.rfind("VmRSS:",0)==0 || line.rfind("VmHWM:",0)==0)std::cout<<i<<' '<<line<<'\n';
    }
}
