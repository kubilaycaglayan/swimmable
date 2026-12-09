#include "../src/mask_layers.h"
#include <limits>
#include <iostream>

int main() {
    ClassArgMax layer;
    ncnn::Option option;
    ncnn::Mat input(4, 1, 2), output;
    float* a = input.channel(0);
    float* b = input.channel(1);
    a[0] = 2; b[0] = 2; // first-index tie
    a[1] = -3; b[1] = -2;
    a[2] = 4; b[2] = 3;
    a[3] = 0; b[3] = -0.f;
    if (layer.forward(input, output, option)) return 1;
    const float* result = output;
    if (result[0] != 0 || result[1] != 1 || result[2] != 0 || result[3] != 0) return 2;
    MaskCast cast;
    if (cast.forward_inplace(output, option) || result[1] != 1) return 3;
    b[0] = std::numeric_limits<float>::quiet_NaN();
    if (layer.forward(input, output, option) == 0) return 4;
    std::cout << "ArgMax first-index ties, negative logits, cast and invalid output checks passed\n";
}
