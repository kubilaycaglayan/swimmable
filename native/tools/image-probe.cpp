#include "image.h"
#include <fstream>
#include <iostream>
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    try {
        auto image=swimmable::decode_image(argv[1]);
        std::ofstream output(argv[2],std::ios::binary);
        output.write(reinterpret_cast<const char*>(image.pixels.data()),image.pixels.size());
        if(!output) return 3;
        std::cout<<"{\"width\":"<<image.width<<",\"height\":"<<image.height<<"}\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
