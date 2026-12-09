#include "crop_selector.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    std::vector<uint8_t> water(224*224),black(224*224);
    std::ifstream a(argv[1],std::ios::binary),b(argv[2],std::ios::binary);
    if(!a.read((char*)water.data(),water.size()) || !b.read((char*)black.data(),black.size())) return 3;
    auto crop=swimmable::select_crop(water.data(),black.data(),224,224);
    if(!crop) {std::cout<<"null\n";return 0;}
    std::cout<<std::setprecision(17)<<"[[";
    for(int i=0;i<4;++i) std::cout<<(i?",":"")<<crop->box[i];
    std::cout<<"]";
    for(double metric:crop->metrics) std::cout<<","<<metric;
    std::cout<<"]\n";
}
