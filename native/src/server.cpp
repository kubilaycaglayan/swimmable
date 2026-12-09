#include "inference.h"
#include "mapped_allocator.h"
#include "latency_profile.h"
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <opencv2/core.hpp>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <stdexcept>
#include <string>

using json=nlohmann::json;
namespace {
std::string sha256(const std::filesystem::path& path) {
    std::ifstream file(path,std::ios::binary);
    if(!file) throw std::runtime_error("artifact_missing");
    EVP_MD_CTX* context=EVP_MD_CTX_new();
    if(!context) throw std::bad_alloc();
    std::array<char,65536> buffer{};
    unsigned char digest[EVP_MAX_MD_SIZE]{};unsigned size=0;
    if(EVP_DigestInit_ex(context,EVP_sha256(),nullptr)!=1) throw std::runtime_error("hash_init_failed");
    while(file.read(buffer.data(),buffer.size()) || file.gcount())
        if(EVP_DigestUpdate(context,buffer.data(),size_t(file.gcount()))!=1) throw std::runtime_error("hash_update_failed");
    if(!file.eof() || EVP_DigestFinal_ex(context,digest,&size)!=1) throw std::runtime_error("hash_failed");
    EVP_MD_CTX_free(context);
    std::ostringstream result;result<<std::hex<<std::setfill('0');
    for(unsigned i=0;i<size;++i) result<<std::setw(2)<<unsigned(digest[i]);
    return result.str();
}
void verify(const std::filesystem::path& directory) {
    std::ifstream source(directory/"manifest.json");
    if(!source) throw std::runtime_error("manifest_missing");
    auto manifest=json::parse(source);
    if(manifest.at("schema_version")!=1 || manifest.at("models").size()!=2)
        throw std::runtime_error("manifest_invalid");
    const std::array<std::array<const char*,3>,2> pinned{{
        {"a1a8f65500d88debe2980c900ccc55b2b8b6d46f6492d3b3ddf2a6b7ad3eb8e4", "e215c7e31b5405d216be218bbde5faf989fc8d39af167aa080eb958ba9a4f871", "75f42fe285449d4cd6acff1bf2ea3ce579bd00716699ceb79066b627fd680516"},
        {"96410800203e3f19b7dab26980ea6413f6f9369bb868e23bfa7f14eca6681fda", "81ccebe5e71317a60101add8965759da6f8107169e75858f07e9944cf3c23344", "2afb0a2fb6260fc153c26032c07a5341f8f895382b33f0abbdce2f21ac139011"}
    }};
    size_t index=0;
    for(const auto& model:manifest.at("models")) {
        if(model.at("source_sha256")!=pinned[index][0] || model.at("param_sha256")!=pinned[index][1] || model.at("bin_sha256")!=pinned[index][2])
            throw std::runtime_error("model_manifest_unpinned");
        ++index;
        for(const auto* field:{"param","bin"}) {
            auto name=model.at(field).get<std::string>();
            if(name.find('/')!=std::string::npos || name.find("..")!=std::string::npos)
                throw std::runtime_error("artifact_name_invalid");
            if(sha256(directory/name)!=model.at(std::string(field)+"_sha256"))
                throw std::runtime_error("artifact_hash_mismatch");
        }
    }
}
std::string read_frame() {
    std::string line;
    for(int next; (next=std::cin.get())!=EOF;) {
        if(next=='\n')return line;
        if(line.size()>=65536)throw std::runtime_error("frame_too_large");
        line.push_back(char(next));
    }
    if(!line.empty())throw std::runtime_error("truncated_frame");
    return {};
}
std::string path_value(const json& request,const char* field) {
    auto value=request.at(field).get<std::string>();
    if(value.empty() || value.size()>4096)throw std::runtime_error("invalid_path");
    return value;
}
}
int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"usage: swimmable-server model-directory\n";return 2;}
    try {
        cv::setNumThreads(4);
        verify(argv[1]);
        MappedAllocator allocator;
        swimmable::Models models(argv[1],&allocator);
        models.warm();
        std::cout<<json{{"version",1},{"type","ready"},{"runtime","ncnn"}}.dump()<<std::endl;
        while(std::cin.peek()!=EOF) {
            auto frame=read_frame();
            auto request=json::parse(frame);
            if(!request.is_object() || request.at("version")!=1 || request.at("type")!="predict")
                throw std::runtime_error("invalid_request");
            auto id=request.at("id");
            if(!id.is_string() || id.get<std::string>().empty() || id.get<std::string>().size()>128)
                throw std::runtime_error("invalid_id");
            auto original=path_value(request,"original");
            auto model_input=path_value(request,"model_input");
            std::string diagnostics;
            if(!request.at("diagnostics").is_null())diagnostics=path_value(request,"diagnostics");
            json response={{"version",1},{"type","response"},{"id",id}};
            if(std::getenv("SWIMMABLE_PROFILE_LATENCY")) std::fprintf(stderr,"latency request_begin\n");
            try {
                auto prediction=swimmable::predict_photo(models,original,model_input,diagnostics);
                if(prediction) {
                    response["state"]="ok";
                    response["result"]={{"waviness",prediction->waviness},{"preprocessing_seconds",prediction->preprocessing_seconds},{"prediction_seconds",prediction->prediction_seconds}};
                } else {response["state"]="no_water";response["result"]=nullptr;}
            } catch(const std::exception& error) {
                std::cerr<<"prediction failed: "<<error.what()<<'\n';
                response["state"]="inference_failed";response["result"]=nullptr;
            }
            { SWIM_PROFILE("server_malloc_trim"); allocator.clear(); malloc_trim(0); }
            if(std::getenv("SWIMMABLE_PROFILE_LATENCY")) std::fprintf(stderr,"latency request_end\n");
            std::cout<<response.dump()<<std::endl;
        }
    } catch(const std::exception& error) {
        std::cerr<<"native server failed: "<<error.what()<<'\n';return 1;
    }
}
