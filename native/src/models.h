#pragma once
#include <net.h>
#include <string>
#include <vector>
namespace swimmable {
class Models {
public:
    explicit Models(const std::string& directory, ncnn::Allocator* allocator=nullptr);
    std::vector<uint8_t> segment(const std::vector<float>& input);
    float regress(const std::vector<float>& input);
    void warm();
private:
    ncnn::Net segmenter_,regressor_;
    static ncnn::Mat run(ncnn::Net& net,const std::vector<float>& input,int size);
};
}
