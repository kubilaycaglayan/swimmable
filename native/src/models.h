#pragma once
#include <net.h>
#include <string>
#include <vector>
namespace swimmable {
class Models {
public:
    explicit Models(const std::string& directory, ncnn::Allocator* allocator=nullptr);
    std::vector<uint8_t> segment(const ncnn::Mat& input);
    float regress(const ncnn::Mat& input);
    void warm();
private:
    ncnn::Net segmenter_,regressor_;
    static ncnn::Mat run(ncnn::Net& net,const ncnn::Mat& input,int size);
};
}
