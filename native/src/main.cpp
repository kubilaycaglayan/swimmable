#include "inference.h"
#include "mapped_allocator.h"
#include <cstdlib>
#include <opencv2/core.hpp>
#include <iostream>
#include <iomanip>
#include <sys/resource.h>
int main(int argc,char** argv) {
    if(argc!=4 && argc!=5) {std::cerr<<"usage: swimmable-infer model-directory photo model-input.jpg [diagnostics]\n";return 2;}
    try {
        cv::setNumThreads(4);
        MappedAllocator allocator;
        swimmable::Models models(argv[1],std::getenv("SWIMMABLE_MMAP")?&allocator:nullptr);models.warm();
        auto result=swimmable::predict_photo(models,argv[2],argv[3],argc==5?argv[4]:"");
        if(!result) {std::cout<<"{\"state\":\"no_water\",\"result\":null}\n";return 0;}
        rusage usage{};getrusage(RUSAGE_SELF,&usage);
        std::cout<<std::setprecision(17)<<"{\"state\":\"ok\",\"result\":{\"waviness\":"<<result->waviness
            <<",\"preprocessing_seconds\":"<<result->preprocessing_seconds<<",\"prediction_seconds\":"<<result->prediction_seconds
            <<"},\"peak_rss_kib\":"<<usage.ru_maxrss<<"}\n";
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';std::cout<<"{\"state\":\"inference_failed\",\"result\":null}\n";return 1;
    }
}
