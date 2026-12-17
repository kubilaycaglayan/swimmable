#pragma once
#include "image.h"
#include "models.h"
#include <optional>
#include <string>
namespace swimmable {
struct Prediction { float waviness; double preprocessing_seconds,prediction_seconds; };
std::optional<Prediction> predict_photo(Models& models,const std::string& original,const std::string& model_input,const std::string& diagnostics="",Image* deferred_release=nullptr);
}
